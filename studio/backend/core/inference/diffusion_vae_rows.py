# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Decode a multi-image Qwen-Image VAE batch in row chunks when the batch does not fit; UNSLOTH_DIFFUSION_VAE_ROW_DECODE=0
turns it off.

Resident plans leave the VAE unsliced (only offload plans slice), and the Qwen-Image VAEs are not the plain KL decode
whose whole-map strips already go per row (``diffusion_vae_strips.full_map_ok``), so a request for 4 images decodes
4 feature maps at once: Qwen-Image-2.1 at 1024 px holds ~6.8 GiB of decode activations at 4 images vs ~1.7 GiB at 1.
Splitting is not free (L4: 4 single-row decodes take ~18% longer than one 4-row decode), so it is priced per card
with the decode admission's class figure (``decode_mib_per_latent`` per row): a batch whose price fits the free
memory decodes as one call, as before; one that does not decodes in the largest row chunks that fit the tile budget's
``FREE_FRACTION`` of it, instead of running out of memory into the OOM ladder, whose tiled retry changes pixels and
on an L4 took 2.2x as long. Each chunk is the whole decode
stack's own call (OOM scope, tile choice, compiled / fused path), so a 1-row chunk decodes exactly as a single-image
request would; one image per request is never touched."""

from __future__ import annotations

import os
from typing import Any, Callable, Optional

ROW_DECODE_ENV = "UNSLOTH_DIFFUSION_VAE_ROW_DECODE"
STATS_ATTR = "_unsloth_vae_rows_stats"
# Single-frame image VAEs of the Wan family whose ``_decode`` the strips do not reproduce.
ROW_DECODE_CLASSES = frozenset({"AutoencoderKLQwenImage", "AutoencoderKLQwenImage21"})


def row_decode_disabled() -> bool:
    return (os.environ.get(ROW_DECODE_ENV) or "").strip().lower() in ("0", "off", "false", "no")


def _elem_scale(vae: Any) -> float:
    try:
        return next(vae.decoder.parameters()).element_size() / 2
    except Exception:  # noqa: BLE001 - no readable decoder weights: price as 16-bit
        return 1.0


def row_mib(vae: Any, z: Any) -> Optional[float]:
    """Decode peak MiB of one row of ``z`` untiled (the class figure the decode admission uses), or None."""
    try:
        from .diffusion_vae_tiling import _fused, _geometry, decode_mib_per_latent

        per_latent = decode_mib_per_latent(_geometry(vae)[0], _fused(vae), type(vae).__name__)
        frames = int(z.shape[2]) if z.dim() == 5 else 1
        return frames * int(z.shape[-2]) * int(z.shape[-1]) * per_latent * _elem_scale(vae)
    except Exception:  # noqa: BLE001 - unknown figures: decode as before
        return None


def _free(vae: Any, z: Any) -> Optional[tuple[float, float]]:
    """(free MiB after the batch's output, decoder bytes per param / 2) by the tile budget's rule; None off CUDA."""
    from .diffusion_vae_tiling import _free_mib
    return _free_mib(vae, z)


def row_chunk(vae: Any, z: Any) -> Optional[int]:
    """Rows per decode call for ``vae.decode(z)``, or None to decode it as one call (as before): a covered class, more
    than one row, not already sliced by the VAE itself, and a batched price over the free memory on ``z``'s card
    (chunks then fit ``FREE_FRACTION`` of it). Unknown figures (off CUDA, unreadable free memory) keep the one call."""
    try:
        if (
            vae is None
            or row_decode_disabled()
            or type(vae).__name__ not in ROW_DECODE_CLASSES
            or bool(getattr(vae, "use_slicing", False))
            or z.dim() not in (4, 5)
            or int(z.shape[0]) < 2
        ):
            return None
        free = _free(vae, z)
        one = row_mib(vae, z)
        if free is None or one is None or one <= 0:
            return None
        from .diffusion_vae_tiling import FREE_FRACTION

        rows = int(z.shape[0])
        if rows * one <= free[0]:
            return None  # the batch fits: one call is faster than chunks and its peak is affordable
        return max(1, min(rows - 1, int(FREE_FRACTION * free[0] // one)))
    except Exception:  # noqa: BLE001 - not a tensor, or unknown figures: stock path
        return None


def decode_rows(
    call: Callable,
    vae: Any,
    args: tuple,
    kwargs: dict,
    chunk: int = 1,
) -> Any:
    """``call`` (the public decode) once per ``chunk`` rows of ``z`` with ``return_dict=False``, into one
    preallocated output in row order; returns what ``decode`` would (a ``DecoderOutput`` unless ``return_dict`` is
    False)."""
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
            "diffusion.vae_rows: %s decodes a %d-image batch %d image(s) at a time (~%.0f MiB per image): the "
            "whole batch does not fit the free memory",
            type(vae).__name__,
            rows,
            chunk,
            row_mib(vae, z) or 0.0,
        )
    if not return_dict:
        return (out,)
    from diffusers.models.autoencoders.vae import DecoderOutput

    return DecoderOutput(sample = out)


__all__ = [
    "ROW_DECODE_CLASSES",
    "ROW_DECODE_ENV",
    "STATS_ATTR",
    "decode_rows",
    "row_decode_disabled",
    "row_chunk",
    "row_mib",
]
