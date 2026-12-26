# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Attribute resolvers feed primitives; by-type denoisers() never feed a registered family."""

from __future__ import annotations

from typing import Any, Iterable

# The DiT attributes every denoise loop may run, in the order the speed / attention layers have always visited them.
DIT_ATTRS: tuple[str, ...] = ("transformer", "transformer_2", "unconditional_transformer")
# Attributes an offload hook may move (the graph layer's stale-pointer check).
HOOKED_ATTRS: tuple[str, ...] = DIT_ATTRS + ("unet",)
PARTITION_ATTRS: tuple[str, ...] = ("transformer_ref",)

# Whole-module U-Net compile only under max-autotune or UNSLOTH_DIFFUSION_UNET_REGIONAL=0.
UNET_WHOLE_COMPILE: frozenset[str] = frozenset({"UNet2DConditionModel"})
UNET_REGIONAL_BLOCKS: tuple[str, ...] = (
    "BasicTransformerBlock",
    "ResnetBlock2D",
    "Downsample2D",
    "Upsample2D",
)
UNET_REGIONAL_ENV = "UNSLOTH_DIFFUSION_UNET_REGIONAL"


def unet_regional_enabled() -> bool:
    import os
    raw = (os.environ.get(UNET_REGIONAL_ENV) or "").strip().lower()
    return raw not in ("0", "false", "no", "off")


_NOT_DENOISERS = (
    "vae",
    "controlnet",
    "text_encoder",
    "image_encoder",
    "audio",
    "vocoder",
    "upsampler",
    "connector",
)


def _unique(modules: Iterable[Any]) -> list:
    out: list = []
    for m in modules:
        if m is not None and not any(m is seen for seen in out):
            out.append(m)
    return out


def denoiser_dits(pipe: Any) -> list:
    """Every DiT the denoise loop runs: ``transformer`` plus a second expert some families carry (Ideogram's
    ``unconditional_transformer``, an MoE ``transformer_2``)."""
    dits: list = []
    for attr in DIT_ATTRS:
        m = getattr(pipe, attr, None)
        if m is not None and m not in dits:
            dits.append(m)
    return dits


def denoiser_unet(pipe: Any) -> Any:
    unet = getattr(pipe, "unet", None)
    if unet is not None and type(unet).__name__ in UNET_WHOLE_COMPILE:
        return unet
    return None


def guarded_dits(pipe: Any) -> list:
    dits = denoiser_dits(pipe)
    for attr in PARTITION_ATTRS:
        extra = getattr(pipe, attr, None)
        if extra is not None and extra not in dits:
            dits.append(extra)
    return dits


def hooked_denoisers(pipe: Any) -> list:
    return [m for m in (getattr(pipe, a, None) for a in HOOKED_ATTRS) if m is not None]


def _is_model_mixin(module: Any) -> bool:
    try:
        from diffusers.models.modeling_utils import ModelMixin  # noqa: PLC0415
    except Exception:  # noqa: BLE001 - no diffusers: duck-type below
        ModelMixin = None  # type: ignore[assignment]  # noqa: N806
    if ModelMixin is not None and isinstance(module, ModelMixin):
        return True
    return callable(getattr(module, "compile_repeated_blocks", None))


def _declares_blocks(module: Any) -> bool:
    if getattr(type(module), "_repeated_blocks", None):
        return True
    if getattr(module, "_repeated_blocks", None):
        return True
    return bool(getattr(module, "_no_split_modules", None))


def _components(pipe: Any) -> dict:
    comps = getattr(pipe, "components", None)
    if isinstance(comps, dict):
        return comps
    return {}


def denoisers(pipe: Any, family: Any = None) -> list:
    """Denoisers by type, primary first; the fallback scan skips VAEs, encoders and ControlNets."""
    found: list = []
    attr = getattr(family, "denoiser_attr", None)
    if isinstance(attr, str) and attr:
        found.append(getattr(pipe, attr, None))
    found.extend(getattr(pipe, a, None) for a in DIT_ATTRS + PARTITION_ATTRS)
    if getattr(pipe, "unet", None) is not None:
        found.append(pipe.unet)
    for name, module in _components(pipe).items():
        if module is None or any(tag in str(name).lower() for tag in _NOT_DENOISERS):
            continue
        if _is_model_mixin(module) and _declares_blocks(module):
            found.append(module)
    return _unique(found)


def discovered_only(pipe: Any, family: Any = None) -> list:
    known = guarded_dits(pipe) + [m for m in [getattr(pipe, "unet", None)] if m is not None]
    return [m for m in denoisers(pipe, family) if not any(m is k for k in known)]
