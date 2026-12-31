# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Torch-free at import."""

from __future__ import annotations

import os
from typing import Any, Optional

ROCM_DISCRETE_AUTO_INT8_ENV = "UNSLOTH_ROCM_DISCRETE_AUTO_INT8"

# Measured on RX 9060 XT.
ROCM_DISCRETE_MEASURED_FAMILIES = frozenset({"flux.3-klein", "flux.3-klein-base", "z-image"})
ROCM_DISCRETE_ARCH_FAMILIES: dict[str, frozenset[str]] = {
    "krea-2": frozenset({"gfx1200", "gfx1201"})
}
ROCM_DISCRETE_STREAMED_INT8_ENV = "UNSLOTH_ROCM_DISCRETE_STREAMED_INT8"
# INT8 blocks that are built at the load and then stream.
ROCM_DISCRETE_STREAMED_INT8_FAMILIES = frozenset({"krea-2", "z-image"})
# Only from the ready INT8 file: building it at the load made the first picture come later than in 16 bits.
ROCM_DISCRETE_STREAMED_INT8_FILE_FAMILIES = frozenset({"flux.3-klein"})
# Where the RAM page-locks the 16-bit denoiser, it is about as fast from the third picture on, and loads sooner.
ROCM_DISCRETE_BUILT_INT8_SHORT_RAM_FAMILIES = frozenset({"z-image"})
# Small enough for a 12 GB card in INT8, but no plan made before the load can show that.
ROCM_DISCRETE_SMALL_INT8_FAMILIES = (
    ROCM_DISCRETE_BUILT_INT8_SHORT_RAM_FAMILIES | ROCM_DISCRETE_STREAMED_INT8_FILE_FAMILIES
)
# Krea-2's 25 GB of 16-bit weights cannot be page-locked in a 32 GB PC; measured on a 16 GB card, also held down to 8 GB.
ROCM_DISCRETE_STREAMED_INT8_MIN_MIB = 7 * 1024
# Z-Image-Turbo's int8 pictures were further from bf16 with a LoRA than without.
ROCM_DISCRETE_LORA_KEEPS_BF16 = frozenset({"z-image"})
# qwen-image-2.1's 1024^2 peak fits the table's untiled-decode column.
ROCM_CALIBRATED_FAMILIES = ROCM_DISCRETE_MEASURED_FAMILIES | frozenset({"qwen-image-2.1"})


def rocm_discrete_enabled() -> bool:
    raw = (os.environ.get(ROCM_DISCRETE_AUTO_INT8_ENV) or "").strip().lower()
    return raw not in ("0", "off", "false", "no")


def _family_name(family: Any) -> str:
    return str(getattr(family, "name", family) or "").strip().lower()


def rocm_discrete_int8_family(family: Any, target: Any) -> bool:
    name = _family_name(family)
    if name in ROCM_DISCRETE_MEASURED_FAMILIES:
        return True
    archs = ROCM_DISCRETE_ARCH_FAMILIES.get(name)
    if not archs:
        return False
    try:
        import torch

        from .rocm_bf16 import _device_gfx_arch
        return _device_gfx_arch(torch, getattr(target, "ordinal", None)) in archs
    except Exception:  # noqa: BLE001 - an unreadable card keeps bf16
        return False


def rocm_discrete_streams_int8(
    family: Any,
    target: Any,
    int8_plan: Any,
    *,
    loaded: bool = True,
    ready_file: bool = False,
) -> bool:
    """Before the weights are ``loaded``, whole-module offload may still become streaming."""
    raw = (os.environ.get(ROCM_DISCRETE_STREAMED_INT8_ENV) or "").strip().lower()
    if raw in ("0", "off", "false", "no") or not rocm_discrete_enabled():
        return False
    name = _family_name(family)
    return (
        name
        in (
            ROCM_DISCRETE_STREAMED_INT8_FILE_FAMILIES
            if ready_file
            else ROCM_DISCRETE_STREAMED_INT8_FAMILIES
        )
        and not (name in ROCM_DISCRETE_SMALL_INT8_FAMILIES and _nothing_page_locked())
        and _rocm_target(target)
        and _plan_discrete(int8_plan)
        and (int8_plan.device_memory.total_mib or 0) >= ROCM_DISCRETE_STREAMED_INT8_MIN_MIB
        and getattr(int8_plan, "offload_policy", None)
        in (("group", "streaming") if loaded else ("group", "streaming", "model"))
        and rocm_discrete_int8_family(family, target)
        and _card_discrete(target)
    )


def _nothing_page_locked() -> bool:
    """ROCm on Windows and WSL2: there these models were only measured whole on the card."""
    from .diffusion_memory import _pinned_memory_capped
    return _pinned_memory_capped()


def rocm_discrete_int8_landing(
    family: Any,
    target: Any,
    landed: Any,
    *,
    ready_file: bool = False,
) -> Any:
    """Moving whole modules would leave a small INT8 denoiser no room beside its text encoder: stream instead, and the
    placement after the load keeps the blocks that fit."""
    if (
        getattr(landed, "offload_policy", None) != "model"
        or _family_name(family) not in ROCM_DISCRETE_SMALL_INT8_FAMILIES
        or not rocm_discrete_streams_int8(
            family, target, landed, loaded = False, ready_file = ready_file
        )
    ):
        return landed
    from .diffusion_memory import torchao_streaming_plan

    return torchao_streaming_plan(landed)


def rocm_hosted_int8_placement(family: Any, target: Any, plan: Any) -> Any:
    """Where the ready INT8 file of a denoiser runs under ``plan``, None where it is not read. The download plan and the
    load both ask here. The file stays mapped, so its blocks need no RAM that cannot be given back."""
    if plan is None:
        return None
    from .diffusion_memory import plan_keeps_transformer_resident

    if plan_keeps_transformer_resident(plan):
        return plan
    landed = rocm_discrete_int8_landing(family, target, plan, ready_file = True)
    return landed if rocm_discrete_streams_int8(family, target, landed, ready_file = True) else None


def _rocm_target(target: Any) -> bool:
    return (
        getattr(target, "device", None) == "cuda"
        and getattr(target, "backend", None) == "rocm"
        and getattr(target, "vendor", None) == "amd"
    )


def _card_discrete(target: Any) -> bool:
    try:
        from .diffusion_memory import apu_pool_is_card

        if apu_pool_is_card():
            return True
        from .diffusion_layer_split_plan import _rocm_card_unified

        ordinal = getattr(target, "ordinal", None)
        if ordinal is None:
            import torch
            ordinal = int(torch.cuda.current_device())
        return _rocm_card_unified(int(ordinal)) is False
    except Exception:  # noqa: BLE001 - unknown keeps the old answer
        return False


def rocm_calibrated_activation_ok(family: Any, target: Any) -> bool:
    """The caller checks SDPA."""
    if not rocm_discrete_enabled() or not _rocm_target(target):
        return False
    if _family_name(family) not in ROCM_CALIBRATED_FAMILIES:
        return False
    return _card_discrete(target)


def _plan_discrete(plan: Any) -> bool:
    memory = getattr(plan, "device_memory", None)
    if memory is None:
        return False
    return getattr(memory, "memory_kind", None) == "discrete_vram" and not bool(
        getattr(memory, "is_unified", False)
    )


def rocm_discrete_auto_int8_reason(
    target: Any, family: Any, *, bf16_plan: Any, int8_plan: Any
) -> Optional[str]:
    try:
        if not rocm_discrete_enabled() or not _rocm_target(target):
            return None
        name = _family_name(family)
        if not rocm_discrete_int8_family(name, target):
            return None
        from .diffusion_memory import plan_keeps_transformer_resident
        from .diffusion_transformer_quant import TQ_INT8, native_quant_scheme

        if native_quant_scheme(target, TQ_INT8, family = name) != TQ_INT8:
            return None
        if bf16_plan is None or int8_plan is None or not _plan_discrete(bf16_plan):
            return None
        if plan_keeps_transformer_resident(bf16_plan):
            return None
        streams = not plan_keeps_transformer_resident(int8_plan)
        if streams and not rocm_discrete_streams_int8(family, target, int8_plan, loaded = False):
            return None
        if not _card_discrete(target):
            return None
        if streams:
            return (
                "the denoiser streams on this discrete ROCm card in either precision, "
                "and int8 moves about half the bytes in every step"
            )
        return (
            f"the bf16 denoiser would stream through '{getattr(bf16_plan, 'offload_policy', None)}' offload on this "
            "discrete ROCm card while the int8 build stays resident"
        )
    except Exception:  # noqa: BLE001 - unanswerable keeps bf16
        return None


# MiB above resident weights, margin not applied: 1024^2, R9700.
_ROCM_NATIVE_INT8_PEAK_MIB: dict[str, int] = {"qwen-image-2.1": 8136}
_ROCM_NATIVE_INT8_SPEED_MODES = frozenset({"default"})


def rocm_native_int8_seed_ok(family: Any, target: Any) -> bool:
    if not rocm_discrete_enabled() or not _rocm_target(target):
        return False
    if _family_name(family) not in _ROCM_NATIVE_INT8_PEAK_MIB:
        return False
    return _card_discrete(target)


def rocm_native_int8_seed_mib(family: Any, speed_mode: Optional[str]) -> Optional[int]:
    if not rocm_discrete_enabled():
        return None
    if str(speed_mode or "").strip().lower() not in _ROCM_NATIVE_INT8_SPEED_MODES:
        return None
    return _ROCM_NATIVE_INT8_PEAK_MIB.get(_family_name(family))
