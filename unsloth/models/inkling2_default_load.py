# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.
"""Default precision for released Inkling 2 checkpoints when no precision flag is passed: bf16 if the weights plus
headroom fit free device memory, else packed NVFP4 experts where supported, else the NF4 copy. Measured on RTX PRO
6000 with LoRA: held-out loss 0.775 bf16, 0.774 packed, 0.779 NF4; step time 4.14 s bf16, 4.60 s packed, 4.23 s NF4."""

import contextvars
import functools
import os
from typing import Optional

__all__ = [
    "INKLING2_DEFAULT_LOAD_ENV",
    "INKLING2_DEFAULT_LOAD_HEADROOM_BYTES",
    "inkling2_default_load_scope",
    "inkling2_auto_packed_experts",
    "inkling2_default_load_pick",
    "inkling2_default_load_device_map",
    "pick_inkling2_default_load",
    "resolve_inkling2_default_load",
    "inkling2_nf4_experts_only",
    "resolve_inkling2_nf4_experts_only",
    "inkling2_resolver_target",
]

INKLING2_DEFAULT_LOAD_ENV = "UNSLOTH_INKLING2_DEFAULT_LOAD"
_CHOICES = ("auto", "16bit", "packed", "4bit")
_ALIASES = {
    "": "auto",
    "bf16": "16bit",
    "bfloat16": "16bit",
    "16": "16bit",
    "nvfp4": "packed",
    "nf4": "4bit",
    "bnb": "4bit",
    "4": "4bit",
}

# Released repos (lowercase) -> (bf16 bytes = 2 x 26.8B params, packed NVFP4 checkpoint bytes).
_INKLING2_RELEASED = {
    "thinkingmachines/inkling-2-mini": (53_600_000_000, 19_530_000_000),
    "unsloth/inkling-2-mini": (53_600_000_000, 19_530_000_000),
}
# Headroom above the weights for training state; 24 GiB covers the 19.3 GB an NF4 Mini run used on an A100-40.
INKLING2_DEFAULT_LOAD_HEADROOM_BYTES = 24 * 1024**3

# None outside a load, "" until the outermost from_pretrained decides, then the pick.
_PICK = contextvars.ContextVar("unsloth_inkling2_default_load", default = None)
_FIT_DEVICE = contextvars.ContextVar("unsloth_inkling2_default_load_device", default = None)

# Opt-in (UNSLOTH_NF4_HYBRID_EXPERTS_ONLY=1): NF4 on routed experts only, attention 16 bit (better KLD, ~2 s more load).
_EXPERTS_ONLY = contextvars.ContextVar("unsloth_inkling2_nf4_experts_only", default = False)
NF4_EXPERTS_ONLY_ENV = "UNSLOTH_NF4_HYBRID_EXPERTS_ONLY"
_HINTED = False
_INKLING2_NF4_EXPERTS_ONLY_BYTES = {
    "thinkingmachines/inkling-2-mini": int(16.1 * 1024**3),
    "unsloth/inkling-2-mini": int(16.1 * 1024**3),
}


def inkling2_default_load_scope(fn):
    """Scope the pick to the outermost from_pretrained; nested delegations reuse it."""

    @functools.wraps(fn)
    def _wrapper(*args, **kwargs):
        if _PICK.get() is not None:
            return fn(*args, **kwargs)
        token = _PICK.set("")
        device_token = _FIT_DEVICE.set(None)
        experts_token = _EXPERTS_ONLY.set(False)
        try:
            return fn(*args, **kwargs)
        finally:
            _EXPERTS_ONLY.reset(experts_token)
            _FIT_DEVICE.reset(device_token)
            _PICK.reset(token)

    return _wrapper


def inkling2_default_load_pick() -> Optional[str]:
    return _PICK.get() or None


def inkling2_auto_packed_experts() -> bool:
    return _PICK.get() == "packed"


def _override() -> str:
    raw = os.environ.get(INKLING2_DEFAULT_LOAD_ENV, "auto").strip().lower()
    value = _ALIASES.get(raw, raw)
    if value not in _CHOICES:
        print(
            f"Unsloth: ignoring {INKLING2_DEFAULT_LOAD_ENV}={raw!r}; expected one of {', '.join(_CHOICES)}."
        )
        return "auto"
    return value


def pick_inkling2_default_load(
    bf16_bytes: int,
    packed_bytes: int,
    free_bytes: Optional[int],
    packed_supported: bool,
    override: str = "auto",
    packed_requested: bool = False,
    headroom_bytes: int = INKLING2_DEFAULT_LOAD_HEADROOM_BYTES,
) -> str:
    if override == "4bit":
        return "4bit"
    if override == "16bit":
        return "16bit"
    if override == "packed" or packed_requested:
        # An explicit packed request still needs the loader that keeps the experts packed, else it would load bf16.
        return "packed" if packed_supported else "4bit"
    if free_bytes is None:
        return "4bit"
    if free_bytes >= bf16_bytes + headroom_bytes:
        return "16bit"
    if packed_supported and free_bytes >= packed_bytes + headroom_bytes:
        return "packed"
    return "4bit"


def _packed_supported() -> bool:
    try:
        import transformers.core_model_loading  # noqa: F401  (5.x weight converters)
    except Exception:
        return False
    from .inkling2_packed import _zoo
    return _zoo() is not None


_UNKNOWN_DEVICE = -1


def _target_device(device_map) -> Optional[int]:
    """CUDA index a caller-chosen single-card map names; None for an automatic map (the current card);
    _UNKNOWN_DEVICE for anything else (CPU, several devices), which keeps NF4."""
    if device_map is None:
        return None
    if isinstance(device_map, str):
        from .loader_utils import is_automatic_device_map
        if is_automatic_device_map(device_map):
            return None
    if isinstance(device_map, dict):
        targets = {str(v) for v in device_map.values()}
        if len(targets) != 1:
            return _UNKNOWN_DEVICE
        device_map = next(iter(device_map.values()))
    if isinstance(device_map, bool):
        return _UNKNOWN_DEVICE
    if isinstance(device_map, int):
        return device_map
    text = str(device_map)
    if text == "cuda":
        return None
    if text.startswith("cuda:") and text[5:].isdigit():
        return int(text[5:])
    return _UNKNOWN_DEVICE


def _current_index() -> int:
    import torch

    local_rank = os.environ.get("LOCAL_RANK") or None
    index = int(local_rank) if local_rank is not None else torch.cuda.current_device()
    return index % torch.cuda.device_count()


def _device_free_bytes(index: Optional[int] = None) -> Optional[int]:
    """Free bytes on the card (None: no CUDA/ROCm, sm<80, unknown card, or no process group when distributed).
    Distributed: the minimum over ranks; every rank reaches the reduce, even after a failed local probe."""
    free = -1
    try:
        import torch
        if torch.cuda.is_available() and index != _UNKNOWN_DEVICE:
            # A per-rank CUDA_VISIBLE_DEVICES leaves one card while LOCAL_RANK counts ranks.
            index = _current_index() if index is None else index % torch.cuda.device_count()
            if torch.version.hip is not None or torch.cuda.get_device_capability(index)[0] >= 8:
                free = int(torch.cuda.mem_get_info(index)[0])
    except Exception:
        free = -1
    try:
        from .loader_utils import is_distributed
        if is_distributed():
            import torch.distributed as dist

            if not (dist.is_available() and dist.is_initialized()):
                return None
            from unsloth_zoo.vllm_utils import _all_reduce_int

            free = _all_reduce_int(free, dist.ReduceOp.MIN)
    except Exception:
        return None
    if free < 0:
        return None
    _FIT_DEVICE.set(index)
    return free


def _released_weights_reachable(
    model_name,
    local_files_only = False,
    use_exact_model_name = False,
    cache_dir = None,
    revision = None,
) -> bool:
    """Offline, the repo the 16bit / packed load will open must be fully cached at the revision it will open; else
    NF4 as before."""
    from .loader_utils import (
        FLOAT_TO_INT_MAPPER,
        INT_TO_FLOAT_MAPPER,
        MAP_TO_UNSLOTH_16bit,
        _complete_in_cache,
        _env_says_offline,
        _resolve_with_mappers,
    )

    if not (bool(local_files_only) or _env_says_offline()):
        return True

    target = str(model_name).strip().rstrip("/")
    if not use_exact_model_name:
        try:
            mapped = _resolve_with_mappers(
                model_name = target,
                load_in_4bit = False,
                load_in_fp8 = False,
                int_to_float = INT_TO_FLOAT_MAPPER,
                float_to_int = FLOAT_TO_INT_MAPPER,
                map_to_unsloth_16bit = MAP_TO_UNSLOTH_16bit,
            )
        except Exception:
            mapped = None
        target = mapped if isinstance(mapped, str) else target
    if target.lower() != str(model_name).strip().rstrip("/").lower():
        revision = None  # the loader drops a revision once the name maps to another repo
    return _complete_in_cache(target, cache_dir, revision)


def inkling2_default_load_device_map(device_map):
    """Packed pick: pin auto placement to the probed card, since transformers sizes experts as bf16 and spills."""
    if _PICK.get() != "packed" or not isinstance(device_map, str):
        return device_map
    from .loader_utils import is_automatic_device_map

    if not is_automatic_device_map(device_map):
        return device_map
    index = _FIT_DEVICE.get()
    if index is None:
        try:
            import torch
            if not torch.cuda.is_available():
                return device_map
            index = _current_index()
        except Exception:
            return device_map
    print(f"Unsloth: placing the packed Inkling 2 load on cuda:{index}, where it fits.")
    return {"": index}


def resolve_inkling2_default_load(
    model_name,
    load_in_4bit,
    load_in_8bit = False,
    load_in_16bit = False,
    load_in_fp8 = False,
    full_finetuning = False,
    fast_inference = False,
    quantization_config = None,
    dtype = None,
    device_map = None,
    local_files_only = False,
    use_exact_model_name = False,
    cache_dir = None,
    max_memory = None,
    free_bytes = None,
    packed_supported = None,
    revision = None,
):
    """(load_in_4bit, load_in_16bit) for a released Inkling 2 repo with no precision flag; call before name mapping."""
    if _PICK.get() not in ("",):
        return load_in_4bit, load_in_16bit
    key = str(model_name).strip().rstrip("/").lower() if model_name is not None else ""
    sizes = _INKLING2_RELEASED.get(key)
    from .fp8_to_nf4 import explicit_4bit_requested

    if (
        sizes is None
        or load_in_4bit is not True
        or explicit_4bit_requested()
        or load_in_8bit
        or load_in_16bit
        or load_in_fp8 not in (False, None)
        or full_finetuning
        or fast_inference
        or quantization_config is not None
        or max_memory  # a caller budget: the probe and the packed pin would ignore it
        or str(dtype).replace("torch.", "") == "float32"  # sizes assume 16 bit weights
        or os.environ.get("UNSLOTH_ENABLE_FULL_FINETUNING", "0") == "1"
        or not _released_weights_reachable(
            model_name, local_files_only, use_exact_model_name, cache_dir, revision
        )
    ):
        _PICK.set("explicit")
        return load_in_4bit, load_in_16bit
    from .inkling2_packed import INKLING2_PACKED_EXPERTS_ENV, inkling2_packed_experts_enabled

    override = _override()
    if free_bytes is None and override == "auto":
        free_bytes = _device_free_bytes(_target_device(device_map))
    if packed_supported is None:
        packed_supported = _packed_supported()
    bf16_bytes, packed_bytes = sizes
    pick = pick_inkling2_default_load(
        bf16_bytes,
        packed_bytes,
        free_bytes,
        packed_supported,
        override = override,
        packed_requested = inkling2_packed_experts_enabled(),
    )
    _PICK.set(pick)
    free = (
        f"{free_bytes / 1024**3:.1f} GiB free" if free_bytes is not None else "free memory unknown"
    )
    how = (
        f" Set {INKLING2_DEFAULT_LOAD_ENV}=4bit or pass load_in_4bit = True for the NF4 copy"
        f" ({INKLING2_DEFAULT_LOAD_ENV}=16bit / packed pick the others)."
    )
    if pick == "16bit":
        print(
            f"Unsloth: loading `{model_name}` with bf16 experts ({free}): more accurate than the NF4 4bit copy."
            + how
        )
        return False, True
    if pick == "packed":
        print(
            f"Unsloth: loading `{model_name}` with its routed experts packed as released NVFP4 ({free}): more "
            f"accurate than the NF4 4bit copy (same as {INKLING2_PACKED_EXPERTS_ENV}=1)." + how
        )
        return False, False
    return load_in_4bit, load_in_16bit


def inkling2_resolver_target(
    model_name,
    revision = None,
    token = None,
    cache_dir = None,
    local_files_only = False,
):
    """(name, revision) the Inkling 2 picks key on. Under UNSLOTH_NF4_HYBRID_EXPERTS_ONLY=1 a LoRA adapter keys on the
    base its adapter_config.json names, so resuming loads that base as loading it directly would; the loader only
    reads the adapter's base after these picks."""
    from .nf4_hybrid import nf4_hybrid_experts_only_mode

    if (
        not isinstance(model_name, str)
        or nf4_hybrid_experts_only_mode() != "force"
        or model_name.strip().rstrip("/").lower() in _INKLING2_NF4_EXPERTS_ONLY_BYTES
    ):
        return model_name, revision
    try:
        import json

        if os.path.isdir(model_name):
            path = os.path.join(model_name, "adapter_config.json")
            path = path if os.path.isfile(path) else None
        else:
            from transformers.utils import find_adapter_config_file
            path = find_adapter_config_file(
                model_name,
                cache_dir = cache_dir,
                token = token,
                revision = revision,
                local_files_only = local_files_only,
            )
        if not path:
            return model_name, revision
        with open(path, encoding = "utf-8") as f:
            adapter = json.load(f)
    except Exception:
        return model_name, revision
    base = adapter.get("base_model_name_or_path") if isinstance(adapter, dict) else None
    if (
        not isinstance(base, str)
        or base.strip().rstrip("/").lower() not in _INKLING2_NF4_EXPERTS_ONLY_BYTES
    ):
        return model_name, revision
    # The loaders open an adapter's base at its default revision, never adapter_config.json's pin.
    return base, None


def inkling2_nf4_experts_only() -> bool:
    return _EXPERTS_ONLY.get()


def _experts_only_fits(needed_bytes: int, free_bytes: Optional[int]) -> bool:
    if free_bytes is None:
        return False
    return needed_bytes + max(2 * 1024**3, int(0.2 * free_bytes)) <= free_bytes


def resolve_inkling2_nf4_experts_only(
    model_name,
    load_in_4bit,
    load_in_16bit = False,
    load_in_8bit = False,
    load_in_fp8 = False,
    full_finetuning = False,
    fast_inference = False,
    quantization_config = None,
    llm_int8_skip_modules = None,
    device_map = None,
    local_files_only = False,
    use_exact_model_name = False,
    cache_dir = None,
    max_memory = None,
    free_bytes = None,
    packed_supported = None,
    dtype = None,
    revision = None,
):
    """(load_in_4bit, load_in_16bit) after the default pick; UNSLOTH_NF4_HYBRID_EXPERTS_ONLY=1 opts into experts-only NF4."""
    unchanged = (load_in_4bit, load_in_16bit)
    if _PICK.get() is None:
        return unchanged
    if _EXPERTS_ONLY.get():
        return False, False  # the outer from_pretrained already decided
    key = str(model_name).strip().rstrip("/").lower() if model_name is not None else ""
    needed = _INKLING2_NF4_EXPERTS_ONLY_BYTES.get(key)
    from .nf4_hybrid import nf4_hybrid_experts_only_mode

    mode = nf4_hybrid_experts_only_mode()
    if (
        needed is None
        or mode == "off"
        or load_in_4bit is not True
        or load_in_8bit
        or load_in_16bit
        or load_in_fp8 not in (False, None)
        or full_finetuning
        or fast_inference
        or quantization_config is not None
        or llm_int8_skip_modules is not None
        or max_memory
        or str(dtype).replace("torch.", "") == "float32"  # the size table assumes 16-bit attention
        or os.environ.get("UNSLOTH_ENABLE_FULL_FINETUNING", "0") == "1"
        or _target_device(device_map) == _UNKNOWN_DEVICE
    ):
        return unchanged
    if mode != "force":
        global _HINTED
        if not _HINTED:
            _HINTED = True
            print(
                "Unsloth: Inkling 2 NF4 also stores attention in 4 bit. "
                f"{NF4_EXPERTS_ONLY_ENV}=1 keeps it in 16 bit (Mini, A100: about 46% lower KLD and 13% faster "
                "steps, for about 2 s longer load and 0.9 GB more GPU memory)."
            )
        return unchanged
    if not _released_weights_reachable(
        model_name, local_files_only, use_exact_model_name, cache_dir, revision
    ):
        print(
            f"Unsloth: {NF4_EXPERTS_ONLY_ENV}=1 needs the released `{model_name}` weights, which are not cached "
            "offline; loading the NF4 4bit copy."
        )
        return unchanged
    if packed_supported is None:
        packed_supported = _packed_supported()
    if not packed_supported:
        print(
            f"Unsloth: {NF4_EXPERTS_ONLY_ENV}=1 needs the packed Inkling 2 expert loader (transformers 5.x weight "
            "converters and a newer unsloth_zoo); loading the NF4 4bit copy."
        )
        return unchanged
    if free_bytes is None:
        free_bytes = _device_free_bytes(_target_device(device_map))
    if not _experts_only_fits(needed, free_bytes):
        free = (
            f"{free_bytes / 1024**3:.1f} GiB free"
            if free_bytes is not None
            else "free memory unknown"
        )
        print(
            f"Unsloth: {NF4_EXPERTS_ONLY_ENV}=1: 16-bit attention for `{model_name}` would not fit this card "
            f"({free}); loading the NF4 4bit copy."
        )
        return unchanged
    _EXPERTS_ONLY.set(True)
    _PICK.set("packed")
    print(
        f"Unsloth: NF4 quantizes only the routed experts of `{model_name}` "
        f"({free_bytes / 1024**3:.1f} GiB free); attention stays in 16 bit ({NF4_EXPERTS_ONLY_ENV}=1)."
    )
    return False, False
