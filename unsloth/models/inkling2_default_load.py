# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.
"""Default precision for the released Inkling 2 checkpoints when the caller passes no precision flag.

``load_in_4bit`` defaults to True, which maps ``thinkingmachines/Inkling-2-Mini`` to the pre-quantized
``unsloth/Inkling-2-Mini-unsloth-bnb-4bit``: its experts are an NF4 re-quantization of the released NVFP4 ones and
start about 0.009 higher in held-out loss. Training on the released weights is more accurate, and the bf16 load is not
slower (RTX PRO 6000 96 GB, LoRA attention + experts, 2 runs each):

- bf16 dequant (``load_in_16bit``): 4.14 s/step, held-out loss 0.8169 -> 0.7751
- packed NVFP4 (``UNSLOTH_INKLING2_PACKED_EXPERTS=1``, ``load_in_4bit = False``): 4.60 s/step, 0.8165 -> 0.7738
- NF4 pre-quant (the old default): 4.23 s/step, 0.826 -> 0.779

So with no explicit flag, the load picks bf16 when the weights plus training headroom fit in the device's free memory,
else the packed NVFP4 experts where this transformers / unsloth_zoo can keep them packed, else NF4 as before. Any
explicit precision request (``load_in_4bit = True`` passed, ``load_in_8bit``, ``load_in_16bit``, ``load_in_fp8``, a
``quantization_config``, full finetuning, vLLM) keeps the old behaviour. ``UNSLOTH_INKLING2_DEFAULT_LOAD`` overrides
the pick: ``auto`` (default), ``16bit``, ``packed`` or ``4bit`` (the old default).
"""

import contextvars
import functools
import os
from typing import Optional

__all__ = [
    "INKLING2_DEFAULT_LOAD_ENV",
    "INKLING2_DEFAULT_LOAD_HEADROOM_BYTES",
    "inkling2_default_load_scope",
    "inkling2_auto_packed_experts",
    "inkling2_default_load_device_map",
    "pick_inkling2_default_load",
    "resolve_inkling2_default_load",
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

# Released Inkling 2 repos (lowercase) -> (bf16 dequantized bytes, packed NVFP4 checkpoint bytes). Mini: 26.8B
# parameters (24 layers x 128 experts x 3 x 2304 x 1152 = 24.5B in experts); the released safetensors total 19.53 GB.
_INKLING2_RELEASED = {
    "thinkingmachines/inkling-2-mini": (53_600_000_000, 19_530_000_000),
    "unsloth/inkling-2-mini": (53_600_000_000, 19_530_000_000),
}
# Free memory kept on top of the weights for LoRA weights, optimizer states, activations and logits. The NF4 Mini run
# on an A100-40 peaked at 34.9 GB with 15.6 GB of weights (19.3 GB on top); 24 GiB leaves margin over that.
INKLING2_DEFAULT_LOAD_HEADROOM_BYTES = 24 * 1024**3

# None outside a load; the pick ("16bit" / "packed" / "4bit" / "explicit") once the outermost from_pretrained made it.
_PICK = contextvars.ContextVar("unsloth_inkling2_default_load", default = None)
# The device whose free memory proved the pick fits, while the load runs.
_FIT_DEVICE = contextvars.ContextVar("unsloth_inkling2_default_load_device", default = None)


def inkling2_default_load_scope(fn):
    """Scope the pick to the outermost from_pretrained: the FastModel delegation inside FastLanguageModel sees the
    pick already made (and the flags it implied), and the packed-experts opt-in ends with the call."""

    @functools.wraps(fn)
    def _wrapper(*args, **kwargs):
        if _PICK.get() is not None:
            return fn(*args, **kwargs)
        token = _PICK.set("")
        device_token = _FIT_DEVICE.set(None)
        try:
            return fn(*args, **kwargs)
        finally:
            _FIT_DEVICE.reset(device_token)
            _PICK.reset(token)

    return _wrapper


def inkling2_auto_packed_experts() -> bool:
    """True while a load runs on the packed NVFP4 experts this module picked."""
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
    """Pure decision: "16bit", "packed" or "4bit". ``free_bytes`` None (no usable accelerator / unknown) keeps 4bit."""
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


def _device_free_bytes() -> Optional[int]:
    """Free memory of the device this rank loads on; None without a CUDA / ROCm device or below sm80 (no bf16).
    Under a distributed launch the minimum over ranks, so every rank picks the same load; None if no process
    group is up yet."""
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        local_rank = os.environ.get("LOCAL_RANK")
        index = int(local_rank) if local_rank is not None else torch.cuda.current_device()
        index = index % torch.cuda.device_count()
        capable = torch.version.hip is not None or torch.cuda.get_device_capability(index)[0] >= 8
        free = int(torch.cuda.mem_get_info(index)[0]) if capable else -1
        from .loader_utils import is_distributed

        if is_distributed():
            import torch.distributed as dist

            if not (dist.is_available() and dist.is_initialized()):
                return None
            from unsloth_zoo.vllm_utils import _all_reduce_int

            free = _all_reduce_int(free, dist.ReduceOp.MIN)
        if free < 0:
            return None
        _FIT_DEVICE.set(index)
        return free
    except Exception:
        return None


def inkling2_default_load_device_map(device_map):
    """Pin an automatic placement to the probed card for a packed pick: transformers sizes the meta experts as bf16,
    so "sequential" / "auto" would spill layers to the CPU although the packed weights fit."""
    index = _FIT_DEVICE.get()
    if _PICK.get() != "packed" or index is None or not isinstance(device_map, str):
        return device_map
    from .loader_utils import is_automatic_device_map

    if not is_automatic_device_map(device_map):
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
    free_bytes = None,
    packed_supported = None,
):
    """Returns ``(load_in_4bit, load_in_16bit)``, changed only for a released Inkling 2 repo loaded with no explicit
    precision flag. Call before the model name is mapped."""
    if _PICK.get() not in ("",):  # outside a load, or already decided by an outer from_pretrained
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
        or os.environ.get("UNSLOTH_ENABLE_FULL_FINETUNING", "0") == "1"
    ):
        _PICK.set("explicit")
        return load_in_4bit, load_in_16bit
    from .inkling2_packed import INKLING2_PACKED_EXPERTS_ENV, inkling2_packed_experts_enabled

    override = _override()
    if free_bytes is None and override == "auto":
        free_bytes = _device_free_bytes()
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
    if (
        pick != "packed"
        or free_bytes is None
        or free_bytes < packed_bytes + INKLING2_DEFAULT_LOAD_HEADROOM_BYTES
    ):
        _FIT_DEVICE.set(None)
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
