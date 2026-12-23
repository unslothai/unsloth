# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Row-chunk multi-image VAE decodes: Qwen-Image ones that exceed free memory (the OOM ladder's tiled retry changes
pixels), and on a Strix Halo PC, whose card memory is the system's RAM, every one of a measured VAE."""

from __future__ import annotations

import os
from typing import Any, Callable, Optional

ROW_DECODE_ENV = "UNSLOTH_DIFFUSION_VAE_ROW_DECODE"
STATS_ATTR = "_unsloth_vae_rows_stats"
# Wan-family single-frame VAEs whose ``_decode`` the strips do not reproduce.
ROW_DECODE_CLASSES = frozenset({"AutoencoderKLQwenImage", "AutoencoderKLQwenImage21"})
# Strix Halo (gfx1151): one picture per call even when the batch fits, because the card's memory is the system's RAM.
# A request of 4 at 1024x1024: MOSS-Image 36.9 -> 23.2 GiB peak, Krea-2 31.4 -> 26.2 GiB, no slower. "batch" keeps
# one call. Other shared-memory PCs (NVIDIA Spark, Macs, other APUs) are not measured and keep the batch while it fits.
SHARED_MEMORY_ARCHS = frozenset({"gfx1151"})
SHARED_MEMORY_CLASSES = frozenset(
    {"AutoencoderKL", "AutoencoderKLFlux2", "AutoencoderKLQwenImage", "AutoencoderKLQwenImage21"}
)


def row_decode_disabled() -> bool:
    return (os.environ.get(ROW_DECODE_ENV) or "").strip().lower() in ("0", "off", "false", "no")


def _one_per_call(vae: Any, z: Any) -> bool:
    if type(vae).__name__ not in SHARED_MEMORY_CLASSES:
        return False
    if (os.environ.get(ROW_DECODE_ENV) or "").strip().lower() == "batch":
        return False
    if getattr(z.device, "type", None) != "cuda":
        return False
    import torch

    from .host_pinning import rocm_is_integrated
    from .rocm_bf16 import normalize_gfx_arch

    if not rocm_is_integrated(z.device):
        return False
    arch = getattr(torch.cuda.get_device_properties(z.device), "gcnArchName", "")
    return normalize_gfx_arch(arch) in SHARED_MEMORY_ARCHS


def _elem_scale(vae: Any) -> float:
    try:
        return next(vae.decoder.parameters()).element_size() / 2
    except Exception:  # noqa: BLE001 - unreadable weights: price as 16-bit
        return 1.0


def row_mib(vae: Any, z: Any) -> Optional[float]:
    try:
        from .diffusion_vae_tiling import _fused, _geometry, decode_mib_per_latent

        per_latent = decode_mib_per_latent(_geometry(vae)[0], _fused(vae), type(vae).__name__)
        frames = int(z.shape[2]) if z.dim() == 5 else 1
        return frames * int(z.shape[-2]) * int(z.shape[-1]) * per_latent * _elem_scale(vae)
    except Exception:  # noqa: BLE001
        return None


def _free(vae: Any, z: Any) -> Optional[tuple[float, float]]:
    from .diffusion_vae_tiling import _free_mib
    return _free_mib(vae, z)


def row_chunk(vae: Any, z: Any) -> Optional[int]:
    """Rows per decode call when a covered batch does not fit free memory on ``z``'s card, or 1 where the card shares
    the system's RAM; None keeps one call."""
    try:
        if (
            vae is None
            or row_decode_disabled()
            or bool(getattr(vae, "use_slicing", False))
            or z.dim() not in (4, 5)
            or int(z.shape[0]) < 2
        ):
            return None
        if _one_per_call(vae, z):
            return 1
        if type(vae).__name__ not in ROW_DECODE_CLASSES:
            return None
        free = _free(vae, z)
        one = row_mib(vae, z)
        if free is None or one is None or one <= 0:
            return None
        from .diffusion_vae_tiling import FREE_FRACTION

        rows = int(z.shape[0])
        if rows * one <= free[0]:
            return None
        return max(1, min(rows - 1, int(FREE_FRACTION * free[0] // one)))
    except Exception:  # noqa: BLE001
        return None


def decode_rows(
    call: Callable,
    vae: Any,
    args: tuple,
    kwargs: dict,
    chunk: int = 1,
) -> Any:
    z = args[0] if args else kwargs["z"]
    rest = list(args[1:])
    kw = {k: v for k, v in kwargs.items() if k != "z"}
    if rest:
        return_dict, rest[0] = rest[0], False
    else:
        return_dict = kw.get("return_dict", True)
        kw["return_dict"] = False
    rows = int(z.shape[0])
    out = None
    chunk = max(1, int(chunk))
    for i in range(0, rows, chunk):
        part = call(z[i : i + chunk], *rest, **kw)[0]
        if out is None:
            out = part.new_empty((rows, *part.shape[1:]))
        out[i : i + chunk].copy_(part)
        del part
    stats = vae.__dict__.setdefault(STATS_ATTR, {"calls": 0, "rows": 0, "chunks": 0})
    stats["calls"] += 1
    stats["rows"] += rows
    stats["chunks"] += -(-rows // chunk)
    logger = vae.__dict__.get("_unsloth_vae_oom_logger")
    if logger is not None and not vae.__dict__.get("_unsloth_vae_rows_logged"):
        vae.__dict__["_unsloth_vae_rows_logged"] = True
        logger.info(
            "diffusion.vae_rows: %s decodes a %d-image batch %d image(s) at a time (~%.0f MiB per image): %s",
            type(vae).__name__,
            rows,
            chunk,
            row_mib(vae, z) or 0.0,
            "the card shares the system's memory"
            if _one_per_call(vae, z)
            else "the whole batch does not fit the free memory",
        )
    if not return_dict:
        return (out,)
    from diffusers.models.autoencoders.vae import DecoderOutput

    return DecoderOutput(sample = out)


__all__ = [
    "ROW_DECODE_CLASSES",
    "ROW_DECODE_ENV",
    "SHARED_MEMORY_ARCHS",
    "SHARED_MEMORY_CLASSES",
    "STATS_ATTR",
    "decode_rows",
    "row_decode_disabled",
    "row_chunk",
    "row_mib",
]
