# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Decode a multi-image Qwen-Image VAE batch one row at a time; UNSLOTH_DIFFUSION_VAE_ROW_DECODE=0 turns it off.

Resident plans leave the VAE unsliced (only offload plans slice), and the Qwen-Image VAEs are not the plain KL decode
whose whole-map strips already go per row (``diffusion_vae_strips.full_map_ok``), so a request for 4 images decoded
4 feature maps at once: on a B200, Qwen-Image-2.1 int8 at 1024 px learned a 7,676 MiB activation peak at 4 images vs
2,419 MiB at 1. Each row here is the whole decode stack's B=1 call (its own OOM scope, tile choice, compiled / fused
path), so a row decodes exactly as its own single-image request would; one image per request is never touched.

Priced per call like the decode admission (``diffusion_vae_tiling.decode_mib_per_latent``): rows only when the
batched decode would hold at least ``MIN_SAVING_MIB`` more than one row, so small batches of small images stay
batched."""

from __future__ import annotations

import os
from typing import Any, Callable, Optional

ROW_DECODE_ENV = "UNSLOTH_DIFFUSION_VAE_ROW_DECODE"
STATS_ATTR = "_unsloth_vae_rows_stats"
# Smallest batched-minus-one-row decode price worth a row loop (a 4-image 512 px Qwen-Image-2.1 decode saves ~1.3 GiB).
MIN_SAVING_MIB = 256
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


def wants_rows(vae: Any, z: Any) -> bool:
    """Whether ``vae.decode(z)`` should go row by row: a covered class, more than one row, not already sliced by the
    VAE itself, and a batched price at least ``MIN_SAVING_MIB`` above one row's."""
    try:
        if (
            vae is None
            or row_decode_disabled()
            or type(vae).__name__ not in ROW_DECODE_CLASSES
            or bool(getattr(vae, "use_slicing", False))
            or z.dim() not in (4, 5)
            or int(z.shape[0]) < 2
        ):
            return False
    except Exception:  # noqa: BLE001 - not a tensor: stock path
        return False
    one = row_mib(vae, z)
    return one is not None and (int(z.shape[0]) - 1) * one >= MIN_SAVING_MIB


def decode_rows(call: Callable, vae: Any, args: tuple, kwargs: dict) -> Any:
    """``call`` (the public decode) once per row of ``z`` with ``return_dict=False``, into one preallocated output
    in row order; returns what ``decode`` would (a ``DecoderOutput`` unless ``return_dict`` is False)."""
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
    for i in range(rows):
        one = call(z[i : i + 1], *rest, **kw)[0]
        if out is None:
            out = one.new_empty((rows, *one.shape[1:]))
        out[i : i + 1].copy_(one)
        del one
    stats = vae.__dict__.setdefault(STATS_ATTR, {"calls": 0, "rows": 0})
    stats["calls"] += 1
    stats["rows"] += rows
    logger = vae.__dict__.get("_unsloth_vae_oom_logger")
    if logger is not None and not vae.__dict__.get("_unsloth_vae_rows_logged"):
        vae.__dict__["_unsloth_vae_rows_logged"] = True
        logger.info(
            "diffusion.vae_rows: %s decodes a %d-image batch one image at a time (each ~%.0f MiB)",
            type(vae).__name__,
            rows,
            row_mib(vae, z) or 0.0,
        )
    if not return_dict:
        return (out,)
    from diffusers.models.autoencoders.vae import DecoderOutput

    return DecoderOutput(sample = out)


__all__ = [
    "MIN_SAVING_MIB",
    "ROW_DECODE_CLASSES",
    "ROW_DECODE_ENV",
    "STATS_ATTR",
    "decode_rows",
    "row_decode_disabled",
    "row_mib",
    "wants_rows",
]
