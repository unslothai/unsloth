# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Discrete ROCm (RDNA) cards: measured activations and AUTO int8 when the bf16 denoiser would stream.

On a discrete ROCm card the planner priced activations with the flat 8 GiB estimate (the measured tables were NVIDIA
only) and AUTO always kept the bf16 denoiser (the torchao ladder is NVIDIA only). On a 16 GB card that streamed the
FLUX.3 Klein DiT (11.1 GB bf16) through group offload: an RX 9060 XT (gfx1200) on a 15 GB host ran 365 s/step, the
unpinned bf16 blocks re-read from disk every step, while the card held 4.3 GB. NVIDIA 16 GB cards take int8 there and
keep the DiT resident. The fix mirrors that for the families measured on an RDNA card:

* ``rocm_calibrated_activation_ok``: the family's measured activation table also prices a discrete ROCm card when a
  sub-quadratic SDPA kernel was seen to run (the caller still checks that), as on NVIDIA.
* ``rocm_discrete_auto_int8_reason``: AUTO takes the native int8 build (``native_quant_scheme``, the same build an
  explicit int8 request makes on ROCm) only when the bf16 plan streams the denoiser and the int8 plan keeps it resident.
  A plan that already holds the bf16 denoiser, an APU (unified memory), an explicit offload mode and every other family
  are unchanged.

* ``rocm_native_int8_seed_mib``: a native int8 denoiser (int8 weights, no torchao) has no static activation seed, so
  a first load with no learned peak streamed the encoders on every request: Qwen-Image-2.1-Turbo on a 32 GB R9700
  (gfx1201) streamed its 9 GB int8 encoder per request (about 100 s per image) until a render recorded a peak, then
  ran 5.3 s per image. The peak that render recorded seeds the first load on a discrete ROCm card.

Kill switch ``UNSLOTH_ROCM_DISCRETE_AUTO_INT8=0`` turns all three off. Torch-free at import."""

from __future__ import annotations

import os
from typing import Any, Optional

ROCM_DISCRETE_AUTO_INT8_ENV = "UNSLOTH_ROCM_DISCRETE_AUTO_INT8"

# Families measured on a discrete RDNA card (RX 9060 XT, gfx1200, 16 GB): int8 resident against bf16 streamed, with
# the measured activation table holding there. Widen per measurement.
ROCM_DISCRETE_MEASURED_FAMILIES = frozenset({"flux.3-klein", "flux.3-klein-base"})
# Families whose measured activation table prices a discrete RDNA card: the Klein pair above, and Qwen-Image-2.1, whose
# learned 1024^2 whole-render peak on an R9700 (gfx1201), 8136 MiB, sits inside the table's untiled-decode column with
# its margin (9177 MiB). On a 16 GB RX 9060 XT the flat estimate kept even the int8 W8A8 DiT streamed, so the resident-only
# RDNA AUTO int8 fell back to streaming the 13.7 GB bf16 DiT.
ROCM_CALIBRATED_FAMILIES = ROCM_DISCRETE_MEASURED_FAMILIES | frozenset({"qwen-image-2.1"})


def rocm_discrete_enabled() -> bool:
    raw = (os.environ.get(ROCM_DISCRETE_AUTO_INT8_ENV) or "").strip().lower()
    return raw not in ("0", "off", "false", "no")


def _family_name(family: Any) -> str:
    return str(getattr(family, "name", family) or "").strip().lower()


def _rocm_target(target: Any) -> bool:
    return (
        getattr(target, "device", None) == "cuda"
        and getattr(target, "backend", None) == "rocm"
        and getattr(target, "vendor", None) == "amd"
    )


def _card_discrete(target: Any) -> bool:
    """True only for a card positively classified discrete (not an APU); unreadable is False. Never raises."""
    try:
        from .diffusion_layer_split_plan import _rocm_card_unified

        ordinal = getattr(target, "ordinal", None)
        if ordinal is None:
            import torch
            ordinal = int(torch.cuda.current_device())
        return _rocm_card_unified(int(ordinal)) is False
    except Exception:  # noqa: BLE001 - unknown keeps the old answer
        return False


def rocm_calibrated_activation_ok(family: Any, target: Any) -> bool:
    """Whether ``family``'s measured activation table may price this discrete ROCm card (SDPA still to be checked)."""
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
    """Why AUTO builds the native int8 denoiser on this discrete ROCm card, else None (bf16 as before): the family is
    measured, the bf16 plan streams the denoiser and the int8 plan keeps it resident. Never raises."""
    try:
        if not rocm_discrete_enabled() or not _rocm_target(target):
            return None
        name = _family_name(family)
        if name not in ROCM_DISCRETE_MEASURED_FAMILIES:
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


# Whole-render peak (MiB above the resident weights, before the measured-peak margin) a native int8 W8A8 denoiser
# recorded on a discrete RDNA card, one 1024x1024 image at the default speed tier: Qwen-Image-2.1-Turbo, R9700
# (gfx1201, ROCm 7.13), int8 text encoder, sliced VAE, 8136 MiB (the learned peak process 2 placed from).
_ROCM_NATIVE_INT8_PEAK_MIB: dict[str, int] = {"qwen-image-2.1": 8136}
_ROCM_NATIVE_INT8_SPEED_MODES = frozenset({"default"})


def rocm_native_int8_seed_ok(family: Any, target: Any) -> bool:
    """Whether a load of ``family`` on ``target`` may seed its native int8 placement (``rocm_native_int8_seed_mib``)."""
    if not rocm_discrete_enabled() or not _rocm_target(target):
        return False
    if _family_name(family) not in _ROCM_NATIVE_INT8_PEAK_MIB:
        return False
    return _card_discrete(target)


def rocm_native_int8_seed_mib(family: Any, speed_mode: Optional[str]) -> Optional[int]:
    """The measured whole-render seed for a native int8 denoiser at ``speed_mode``, or None (unmeasured)."""
    if not rocm_discrete_enabled():
        return None
    if str(speed_mode or "").strip().lower() not in _ROCM_NATIVE_INT8_SPEED_MODES:
        return None
    return _ROCM_NATIVE_INT8_PEAK_MIB.get(_family_name(family))
