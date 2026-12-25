# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Discrete ROCm (RDNA) cards: measured activation tables, AUTO int8 and the native int8 seed, per measured family.

Torch-free at import; ``UNSLOTH_ROCM_DISCRETE_AUTO_INT8=0`` turns all of it off."""

from __future__ import annotations

import os
from typing import Any, Optional

ROCM_DISCRETE_AUTO_INT8_ENV = "UNSLOTH_ROCM_DISCRETE_AUTO_INT8"

# Measured on RX 9060 XT (z-image: int8 resident 13.4-18.9 s/image, bf16 streamed 190-326 s); widen per measurement.
ROCM_DISCRETE_MEASURED_FAMILIES = frozenset({"flux.3-klein", "flux.3-klein-base", "z-image"})
# Measured on one chip only (Krea-2: R9700).
ROCM_DISCRETE_ARCH_FAMILIES: dict[str, frozenset[str]] = {"krea-2": frozenset({"gfx1201"})}
# With a LoRA the bf16 model stays: Z-Image-Turbo's int8 pictures were further from bf16 with one than without (LPIPS 0.079
# against 0.044, 8 prompts, paired +0.035 [0.011, 0.057], RX 9060 XT).
ROCM_DISCRETE_LORA_KEEPS_BF16 = frozenset({"z-image"})
# The measured pair, plus qwen-image-2.1: its 1024^2 peak (8136 MiB, R9700) fits the table's untiled-decode column.
ROCM_CALIBRATED_FAMILIES = ROCM_DISCRETE_MEASURED_FAMILIES | frozenset({"qwen-image-2.1"})


def rocm_discrete_enabled() -> bool:
    raw = (os.environ.get(ROCM_DISCRETE_AUTO_INT8_ENV) or "").strip().lower()
    return raw not in ("0", "off", "false", "no")


def _family_name(family: Any) -> str:
    return str(getattr(family, "name", family) or "").strip().lower()


def rocm_discrete_int8_family(family: Any, target: Any) -> bool:
    """Whether AUTO may weigh int8 against a streamed bf16 for ``family`` on ``target``'s card. Never raises."""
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


def _rocm_target(target: Any) -> bool:
    return (
        getattr(target, "device", None) == "cuda"
        and getattr(target, "backend", None) == "rocm"
        and getattr(target, "vendor", None) == "amd"
    )


def _card_discrete(target: Any) -> bool:
    """True only for a card positively classified discrete (not an APU), or an APU whose pool this load treats as a
    card; unreadable is False."""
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
    """Whether the measured activation table may price this discrete ROCm card (the caller checks SDPA)."""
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
        if not plan_keeps_transformer_resident(int8_plan):
            return None
        if not _card_discrete(target):
            return None
        return (
            f"the bf16 denoiser would stream through '{getattr(bf16_plan, 'offload_policy', None)}' offload on this "
            "discrete ROCm card while the int8 build stays resident"
        )
    except Exception:  # noqa: BLE001 - unanswerable keeps bf16
        return None


# Raw whole-render peak (MiB above resident weights, margin not yet applied): Qwen-Image-2.1-Turbo, 1024^2, R9700.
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
