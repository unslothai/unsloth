# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.
"""NF4 on hybrid MoE models quantizes only the routed experts by default.

Qwen4 MoE (Qwen4-35B-A3B) and Qwen4 Exp (Qwen3.8-Flash-Next) mix full attention (with a sparse indexer and PLE
projections), Gated DeltaNet linear attention, a shared expert and routed experts. NF4 on every linear costs
measurable loss on these, while NF4 on the routed experts alone tracks BF16 closely; the experts hold almost all
of the bytes, so the rest costs little to keep in 16 bit. This is also what the official FP8 checkpoints and
Unsloth's MoE-only bnb-4bit uploads of these models keep in 16 bit.

Only Unsloth's own BitsAndBytesConfig gets the list: a caller's quantization_config or llm_int8_skip_modules is
used as given, and UNSLOTH_NF4_HYBRID_EXPERTS_ONLY=0 quantizes every linear again. The 16-bit modules are kept
only when the load still fits fully resident on as many GPUs as the old NF4 load: if either load would offload
anything (offload_layers = "auto" decides from its own plan) or the new one needs more cards, the old list is
used and one line says why, so nothing gets slower. UNSLOTH_NF4_HYBRID_EXPERTS_ONLY=1 keeps them regardless.
"""

import os

__all__ = [
    "NF4_HYBRID_EXPERTS_ONLY_ENV",
    "nf4_hybrid_experts_only_mode",
    "nf4_hybrid_experts_only_applies",
    "nf4_hybrid_skip_modules",
    "nf4_hybrid_load_skip_modules",
    "nf4_hybrid_experts_only_fits",
    "nf4_hybrid_resident_decision",
    "nf4_hybrid_auto_offload_decision",
    "nf4_hybrid_auto_resident_fits",
    "nf4_hybrid_prefetch_sizes",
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


def _max_memory_budgets(max_memory, devices):
    """{cuda index: bytes} from a caller's max_memory, or None when none was given. Devices it leaves out get
    no budget (the planner and accelerate do not place weights there)."""
    if not max_memory:
        return None
    from accelerate.utils import convert_file_size_to_int

    budgets = {}
    for key, value in dict(max_memory).items():
        if isinstance(key, str) and key.startswith("cuda:") and key[5:].isdigit():
            key = int(key[5:])
        if isinstance(key, int) and not isinstance(key, bool) and key in devices:
            budgets[key] = int(convert_file_size_to_int(value))
    return budgets


def _cards_needed(weights, free):
    """Fewest leading cards (primary first) that hold `weights` plus max(2 GiB, 20% of their free memory), the
    share the device-map planner keeps for activations; None when even all of them do not."""
    total = 0
    for k, f in enumerate(free, 1):
        total += f
        if weights + max(2 * _GIB, int(0.2 * total)) <= total:
            return k
    return None


def nf4_hybrid_resident_decision(old, new, free):
    """(keep, reason): keep the 16-bit modules only when the new load fits fully resident on as many cards as the
    old one, so nothing is offloaded or spread that was not before."""
    old_cards, new_cards = _cards_needed(old, free), _cards_needed(new, free)
    if new_cards is not None and new_cards == old_cards:
        return True, None
    if old_cards is None:
        return False, "the NF4 load does not fit the free GPU memory either way"
    if new_cards is None:
        return False, "they would not fit the free GPU memory"
    return False, f"they would need {new_cards} GPUs instead of {old_cards}"


_SIZES = {}  # header sizing started early by nf4_hybrid_prefetch_sizes: key -> [thread, result, error]


def _sizes_key(
    model_name,
    base,
    hybrid,
    revision,
    subfolder,
    variant,
    dtype_bytes = 2,
):
    return (
        str(model_name),
        revision,
        subfolder or "",
        variant,
        tuple(base),
        tuple(hybrid),
        dtype_bytes,
    )


def _compute_header_sizes(
    model_name,
    base,
    hybrid,
    token,
    revision,
    subfolder,
    cache_dir,
    local_files_only,
    variant,
    dtype_bytes = 2,
):
    """(old, new) weight bytes of the NF4 load without and with the 16-bit modules, from the safetensors headers.
    A downloaded snapshot answers from disk; only a checkpoint not on disk yet asks the Hub."""
    from ..parallel_auto import _checkpoint_tensors, checkpoint_estimate

    hub = dict(
        token = token,
        revision = revision,
        subfolder = subfolder or "",
        cache_dir = cache_dir,
        variant = variant,
    )
    try:
        tensors = _checkpoint_tensors(model_name, local_files_only = True, **hub)
    except Exception:
        if local_files_only:
            raise
        tensors = _checkpoint_tensors(model_name, local_files_only = False, **hub)
    # The kept modules load in the model dtype (4 bytes for a float32 load), as do the old list's.
    old, _ = checkpoint_estimate(
        tensors, load_in_4bit = True, dtype_bytes = dtype_bytes, skip_modules = list(base)
    )
    new, _ = checkpoint_estimate(
        tensors, load_in_4bit = True, dtype_bytes = dtype_bytes, skip_modules = list(base) + list(hybrid)
    )
    return old, new


def nf4_hybrid_prefetch_sizes(
    model_name,
    base_skip_modules,
    hybrid_skip_modules,
    token = None,
    revision = None,
    subfolder = "",
    cache_dir = None,
    local_files_only = False,
    variant = None,
    dtype_bytes = 2,
):
    """Start the header sizing on a daemon thread, so it overlaps the loader's planning instead of adding to it."""
    import threading

    key = _sizes_key(
        model_name,
        base_skip_modules,
        hybrid_skip_modules,
        revision,
        subfolder,
        variant,
        dtype_bytes,
    )
    entry = [None, None, None]

    def run():
        try:
            entry[1] = _compute_header_sizes(
                model_name, base_skip_modules, hybrid_skip_modules, token, revision, subfolder, cache_dir,
                local_files_only, variant, dtype_bytes,
            )  # fmt: skip
        except Exception as error:
            entry[2] = error

    entry[0] = threading.Thread(target = run, name = "unsloth-nf4-hybrid-sizes", daemon = True)
    _SIZES[key] = entry
    entry[0].start()


def _header_sizes(
    model_name,
    base,
    hybrid,
    token,
    revision,
    subfolder,
    cache_dir,
    local_files_only,
    variant,
    dtype_bytes = 2,
):
    entry = _SIZES.pop(
        _sizes_key(model_name, base, hybrid, revision, subfolder, variant, dtype_bytes), None
    )
    if entry is None:
        return _compute_header_sizes(
            model_name,
            base,
            hybrid,
            token,
            revision,
            subfolder,
            cache_dir,
            local_files_only,
            variant,
            dtype_bytes,
        )
    entry[0].join()
    if entry[2] is not None:
        raise entry[2]
    return entry[1]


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
    max_memory = None,
    dtype_bytes = 2,
):
    """(keep, extra_bytes, reason) for a load without offload_layers = "auto", sized from the checkpoint's
    safetensors headers: keep only when the load with the 16-bit modules fits fully resident on as many cards
    as the old NF4 load (nf4_hybrid_resident_decision). A load it cannot size falls back to the old list."""
    if nf4_hybrid_experts_only_mode() == "force":
        return True, None, None
    try:
        import torch

        if not torch.cuda.is_available() or torch.cuda.device_count() == 0:
            return True, None, None  # no GPU to fit: the CPU loader has its own list
        current = torch.cuda.current_device()
        if isinstance(device_map, dict) and any(v in ("cpu", "disk") for v in device_map.values()):
            return False, None, "the device map already offloads part of the model"
        if int(os.environ.get("WORLD_SIZE", "1") or 1) > 1:
            devices = [current]  # each rank holds what it loads on its own card
        else:
            devices = _placement_devices(device_map, torch.cuda.device_count(), current)
        if not devices:
            return False, None, "the device map is not one this check can size"
        if isinstance(device_map, dict) and len(devices) > 1:
            # The loader keeps the caller's per-module placement, so pooled free memory cannot vouch for each card.
            return False, None, "the device map pins modules to several GPUs"
        budgets = _max_memory_budgets(max_memory, devices)
        if budgets is not None:
            devices = [d for d in devices if d in budgets]
            if not devices:
                return False, None, "max_memory leaves no GPU this check can size"
        old, new = _header_sizes(
            model_name, base_skip_modules, hybrid_skip_modules, token, revision, subfolder, cache_dir,
            local_files_only, variant, dtype_bytes,
        )  # fmt: skip
        free = [int(torch.cuda.mem_get_info(d)[0]) for d in devices]
        if budgets is not None:
            free = [min(f, budgets[d]) for f, d in zip(free, devices)]
    except Exception as error:
        return False, None, f"their size could not be checked ({type(error).__name__})"
    keep, reason = nf4_hybrid_resident_decision(old, new, free)
    return keep, max(0, new - old), reason


def nf4_hybrid_auto_offload_decision(old_plan):
    """offload_layers = "auto", from the block swap planner's plan of the old NF4 load `(layers, device_map,
    embedding)`: (False, reason) when it already offloads anything (a layer or the embedding), else (True, None)
    and the 16-bit modules still need nf4_hybrid_auto_resident_fits."""
    layers, _, embedding = old_plan
    if layers or embedding:
        what = f"{layers} decoder layers" if layers else "the input embedding"
        return False, f'offload_layers = "auto" already offloads {what} to host RAM'
    return True, None


def nf4_hybrid_auto_resident_fits(
    model_name,
    base_skip_modules,
    hybrid_skip_modules,
    budgets,
    reserve_bytes,
    token = None,
    revision = None,
    subfolder = "",
    cache_dir = None,
    local_files_only = False,
    variant = None,
    dtype_bytes = 2,
):
    """(keep, extra_bytes, reason) once the planner placed the old NF4 load fully resident: no second planning
    pass, only the safetensors headers of both lists against the planner's own per-card budgets and training
    reserve. One card: the new weights, a quarter of the added bytes as margin and the reserve must fit its
    budget. More cards: the same card count as the old load, each card's budget less the reserve."""
    try:
        if not budgets:
            return False, None, "the planner reported no GPU budget"
        old, new = _header_sizes(
            model_name, base_skip_modules, hybrid_skip_modules, token, revision, subfolder, cache_dir,
            local_files_only, variant, dtype_bytes,
        )  # fmt: skip
    except Exception as error:
        return False, None, f"their size could not be checked ({type(error).__name__})"
    extra = max(0, new - old)
    cards = [int(budgets[d]) for d in sorted(budgets)]
    if len(cards) == 1:
        if new + extra // 4 + int(reserve_bytes or 0) <= cards[0]:
            return True, extra, None
        return False, extra, 'offload_layers = "auto" would then have to offload part of the model'
    # Same rule per card as one card: the planner keeps the training reserve on every card it uses.
    room = [max(0, c - int(reserve_bytes or 0)) for c in cards]

    def needed(weights):
        total = 0
        for k, r in enumerate(room, 1):
            total += r
            if weights <= total:
                return k
        return None

    old_cards, new_cards = needed(old), needed(new + extra // 4)
    if new_cards is not None and new_cards == old_cards:
        return True, extra, None
    if new_cards is None:
        return False, extra, 'offload_layers = "auto" would then have to offload part of the model'
    return False, extra, f"they would need {new_cards} GPUs instead of {old_cards}"


def _map_cards(device_map):
    if isinstance(device_map, dict):
        return len({v for v in device_map.values() if v not in ("cpu", "disk", "meta")}) or 1
    return 1
