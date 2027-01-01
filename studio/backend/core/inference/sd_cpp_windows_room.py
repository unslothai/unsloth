# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Windows backs the card's memory with RAM plus page file, so the picture engine's weights can count twice."""

from __future__ import annotations

from typing import Any, NamedTuple, Optional, Sequence

# MiB beside the weights, 1024x1024 on Windows. CUDA: RTX 5090 shown as 8, 12 and 16 GB. Vulkan: 690 to 980 on a Radeon 8060S.
ENGINE_MIB = {"cuda": 2_360, "vulkan": 1_000}
_PICTURE_MIB = 1_024
_SPARE_MIB = 256
# sd.cpp src/core/backend_fit.cpp: what its own placement keeps free.
_FIT_CARD_MIB = 512
_FIT_COMPUTE_MIB = 2_048
# Part of the text encoder's file that is read: FLUX.2 klein stops after layer 27 of 36. Others count whole.
_ENCODER_READ = {"flux.2-klein": 0.775, "z-image": 0.975}


class Weights(NamedTuple):
    """File sizes in MiB, and the part of the text encoder and of the VAE that a picture reads."""

    denoiser: int
    encoder: int
    vae: int
    encoder_read: int
    vae_read: int


def weights_of(files: Any, family: Optional[str]) -> Weights:
    from .sd_cpp_multigpu import TEXT_ENCODER_FIELDS, file_mib

    encoder = sum(file_mib(getattr(files, f, None)) for f in TEXT_ENCODER_FIELDS)
    vae = file_mib(getattr(files, "vae", None))
    read = int(encoder * _ENCODER_READ.get(family or "", 1.0))
    return Weights(file_mib(getattr(files, "diffusion_model", None)), encoder, vae, read, vae // 2)


def own_placement_needs(w: Weights, card_mib: int, ram_mib: int) -> int:
    """RAM plus page file, without ENGINE_MIB, when the engine places the weights itself: on the card, else in RAM, else on disk."""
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
    on_card = w.denoiser + w.encoder_read
    if not off_card:
        on_card += w.vae + _PICTURE_MIB
    return held + min(card, on_card)


def offload_needs(w: Weights, flags: Sequence[str]) -> int:
    """The same for weights that wait in RAM, or in their files, and pass through the card one part at a time."""
    encoder = 0 if "--clip-on-cpu" in flags else w.encoder_read
    held = 0 if "--mmap" in flags else w.denoiser + w.encoder_read + w.vae_read
    return held + max(encoder, w.denoiser + _PICTURE_MIB)


def resident_needs(w: Weights) -> int:
    return w.denoiser + w.encoder_read + w.vae + _PICTURE_MIB


def smallest(w: Weights, flags: Sequence[str], room_mib: int) -> tuple[str, ...]:
    """``room_mib`` without ENGINE_MIB. ``flags`` with the weights read from their files, and the text encoder on the processor where it must."""
    out = tuple(flags)
    if "--mmap" not in out:
        out += ("--mmap",)
    if "--clip-on-cpu" not in out and offload_needs(w, out) + _SPARE_MIB > room_mib:
        at = out.index("--offload-to-cpu") + 1
        out = (*out[:at], "--clip-on-cpu", *out[at:])
    return out
