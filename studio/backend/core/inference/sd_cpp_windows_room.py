# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Windows backs the card with RAM plus page file, so weights can count twice."""

from __future__ import annotations

from typing import Any, NamedTuple, Optional, Sequence

# MiB at 1024x1024, measured on an RTX 5090 and a Radeon 8060S.
ENGINE_MIB = {"cuda": 2_360, "vulkan": 1_000}
_PICTURE_MIB = 1_024
_RESIDENT_PICTURE_MIB = 1_712
# Studio's own CUDA context, which the engine was seen to fill too.
STUDIO_ON_CARD_MIB = {"cuda": 448}
# Equal starts differ by 38 MiB, rule and peak by 55.
_MARGIN_MIB = 64
_SPARE_MIB = 256
# sd.cpp src/core/backend_fit.cpp
_FIT_CARD_MIB = 512
_FIT_COMPUTE_MIB = 2_048
# klein stops after layer 27 of 36.
_ENCODER_READ = {"flux.2-klein": 0.775, "qwen-image-2.1": 0.9, "z-image": 0.975}
_DECODE_MIB = {"qwen-image-2.1": 6_740}


class Weights(NamedTuple):
    denoiser: int
    encoder: int
    vae: int
    encoder_read: int
    vae_read: int
    decode: int = 2_816


def weights_of(files: Any, family: Optional[str]) -> Weights:
    from .sd_cpp_multigpu import TEXT_ENCODER_FIELDS, file_mib

    encoder = sum(file_mib(getattr(files, f, None)) for f in TEXT_ENCODER_FIELDS)
    vae = file_mib(getattr(files, "vae", None))
    read = int(encoder * _ENCODER_READ.get(family or "", 1.0))
    return Weights(
        file_mib(getattr(files, "diffusion_model", None)),
        encoder,
        vae,
        read,
        vae // 2,
        _DECODE_MIB.get(family or "", 2_816),
    )


def own_placement_needs(
    w: Weights,
    card_mib: int,
    ram_mib: int,
    studio_mib: int = 0,
) -> int:
    card = max(0, card_mib - _FIT_CARD_MIB)
    ram = max(0, ram_mib - max(2_048, ram_mib // 10))
    left, off_card, held = card, 0, 0
    for size, read in (
        (w.denoiser, w.denoiser),
        (w.encoder, w.encoder_read),
        (w.vae, w.vae_read),
    ):
        if size + _FIT_COMPUTE_MIB + off_card <= left:
            left -= size
            continue
        off_card = max(off_card, size)
        if size <= ram:
            ram -= size
            held += read
    on_card = w.denoiser + max(w.encoder_read, w.vae_read + w.decode)
    if not off_card:
        on_card += w.vae + _RESIDENT_PICTURE_MIB
    return held + min(card + studio_mib, on_card) + _MARGIN_MIB


def offload_needs(w: Weights, flags: Sequence[str]) -> int:
    encoder = 0 if "--clip-on-cpu" in flags else w.encoder_read
    held = 0 if "--mmap" in flags else w.denoiser + w.encoder_read + w.vae_read
    return held + max(encoder, w.denoiser + _PICTURE_MIB, w.vae_read + w.decode) + _SPARE_MIB


def resident_needs(w: Weights) -> int:
    return w.denoiser + w.encoder_read + w.vae + _RESIDENT_PICTURE_MIB + _MARGIN_MIB


def smallest(w: Weights, flags: Sequence[str], room_mib: int) -> tuple[str, ...]:
    out = tuple(flags)
    if "--mmap" not in out:
        out += ("--mmap",)
    if "--clip-on-cpu" not in out and w.encoder_read + _SPARE_MIB > room_mib:
        at = out.index("--offload-to-cpu") + 1
        out = (*out[:at], "--clip-on-cpu", *out[at:])
    return out
