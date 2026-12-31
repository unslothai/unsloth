# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Changing quant fields on a family with a hosted checkpoint needs a rebuild and republish."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass(frozen = True)
class AutoPrefer:
    floor: tuple[int, int]
    schemes: tuple[str, ...]
    consumer_ok: bool = False
    gated: bool = False
    backend: Optional[str] = None


@dataclass(frozen = True)
class ConvRotSpec:
    """group 0: the hosted file's rotation is baked in, none at runtime."""

    group: int
    suffixes: tuple[str, ...]
    filename: Optional[str] = None
    repo: Optional[str] = None
    variant_repos: tuple[str, ...] = ()
    default_on: bool = False
    hosted_plain: bool = False


@dataclass(frozen = True)
class UntiledVae:
    """Byte counts are for an fp16 decoder; the caller scales by element size."""

    bytes_per_latent_pixel: Optional[float] = None
    output_scale: Optional[tuple[int, int]] = None
    bytes_per_frame_latent_pixel: Optional[float] = None
    temporal_scale: Optional[int] = None
    measured_margin: Optional[tuple[float, int]] = None
    measured_up_to: tuple[int, int] = (0, 0)


@dataclass(frozen = True)
class FamilyProfile:
    int8_exclude_tokens: tuple[str, ...] = ()
    int8_runtime_quant_tokens: tuple[str, ...] = ()
    int8_streamed_weight_only_tokens: tuple[str, ...] = ()
    # RAM the 8-bit copies of the runtime_quant layers take when the card does not hold the denoiser.
    int8_ram_copies_mib: int = 0
    quant_exclude_tokens: tuple[str, ...] = ()
    fp8_exclude_tokens: tuple[str, ...] = ()
    # Dequantised to bf16 at load, not excluded, so hosted fp8 files still validate.
    fp8_weight_only_tokens: tuple[str, ...] = ()
    int8_pad_tokens: tuple[str, ...] = ()
    int8_convrot: Optional[ConvRotSpec] = None
    int8_rotate_hosted: tuple[str, ...] = ()
    int8_hosted_weight_only: tuple[str, ...] = ()
    int8_float_input: tuple[tuple[str, int], ...] = ()
    nvfp4_zero_row_tokens: tuple[str, ...] = ()
    scheme_deny: frozenset[str] = frozenset()
    train_scheme_deny: frozenset[str] = frozenset()
    auto_prefer: Optional[AutoPrefer] = None
    auto_scheme_skip: frozenset[str] = frozenset()
    auto_bf16_when_resident: Optional[str] = None
    rdna_auto_w8a8: Optional[str] = None
    rdna_explicit_w8a8: Optional[str] = None
    turing_auto_int8: Optional[str] = None
    turing_auto_int8_variants: tuple[tuple[str, str], ...] = ()
    turing_int8_auto_eager: tuple[tuple[str, str], ...] = ()
    auto_prequant_when_resident: frozenset[str] = frozenset()
    te_int8_skip: Optional[tuple[int, int]] = None
    untiled_vae: Optional[UntiledVae] = None
    preview_factors: Optional[str] = None
    # Keyed by lowercased upstream repo id.
    auto_static_skip: tuple[tuple[str, tuple[tuple[str, int], ...]], ...] = ()
    # "1" computes, "0" skips; applies only at the mask's step count.
    auto_static_skip_masks: tuple[tuple[str, tuple[tuple[str, str], ...]], ...] = ()
    # Exact lowercased match, safetensors-only, no remote code.
    trusted_repos: tuple[str, ...] = ()
    quant_names: tuple[str, ...] = ()
    compile_static: bool = False
    stg_compile_adapter: bool = False
    compile_from_render_one: Optional[str] = None


DEFAULT_PROFILE = FamilyProfile()


def _families() -> tuple[Any, ...]:
    from .diffusion_families import _FAMILIES as image
    from .video_families import _FAMILIES as video
    return (*image, *video)


def profile_table(attr: str, *, quant: bool = False) -> dict[str, Any]:
    table: dict[str, Any] = {}
    for fam in _families():
        profile = getattr(fam, "profile", DEFAULT_PROFILE)
        value = getattr(profile, attr)
        if value is None or value == () or value == frozenset():
            continue
        table[fam.name] = value
        if quant:
            for name in profile.quant_names:
                table.setdefault(name, value)
    return table


def compile_from_render_one_reason(family: Any) -> Optional[str]:
    if family is None:
        return None
    return profile_for(family).compile_from_render_one


def profile_for(family: Any) -> FamilyProfile:
    profile = getattr(family, "profile", None)
    if isinstance(profile, FamilyProfile):
        return profile
    name = getattr(family, "name", None)
    if name:
        for fam in _families():
            if fam.name == name:
                return fam.profile
    return DEFAULT_PROFILE


def trusted_repo_ids(families: Any) -> frozenset[str]:
    ids: set[str] = set()
    for fam in families:
        named = [fam.base_repo]
        named += list(getattr(fam, "named_variant_bases", ()) or ())
        named += list(getattr(fam, "train_base_repos", ()) or ())
        named += [row[0] for row in getattr(fam, "prequant_variant_repos", ()) or ()]
        named += list(getattr(fam, "profile", DEFAULT_PROFILE).trusted_repos)
        ids.update(r.strip().lower() for r in named if r)
    return frozenset(r for r in ids if not r.startswith("unsloth/"))
