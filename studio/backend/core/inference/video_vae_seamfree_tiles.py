# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Seam-free tiled decode for the Wan-lineage and HunyuanVideo-1.5 video VAEs.

Every video load turns on diffusers' tiling (video.py), and a tiled decode of these VAEs (always on Apple MPS; on CUDA
and CPU when the untiled decode does not fit, under sequential offload, and on SPEED_OFF) ran diffusers' stock
geometry: 256 px tiles with 64 px linear blends. That is the geometry Studio already replaced for the image VAEs of the
same lineage (Qwen-Image, Qwen-Image-2.1, ``diffusion_vae_tiling``): at 16x (Wan2.2-TI2V-5B, Cosmos3,
HunyuanVideo-1.5) a tile is 16 latents with a 4-latent blend, at 8x (Wan2.1, Wan2.2-A14B) 32 latents with an 8-latent
blend. The decoder sees further than the blend past a tile edge, so each tile edge shows as a line.

Here the tiles take the image VAEs' floor: at least 32 latents (or the caller's tile when larger, as
``video_vae_untiled``'s wide plans set it), overlaps of at least 16 latents, the last tile edge-aligned, and the
normalised blend of ``diffusion_vae_tiling.axis_weights`` (no weight within 4 latents of a shared edge). Each tile is
the VAE's own untiled decode over every frame, causal cache included, as in the stock loop. An OOM retries once in the
stock tiles. ``UNSLOTH_VIDEO_VAE_SEAMFREE_TILES=0`` keeps the stock tiles.
"""

from __future__ import annotations

import os
import types
from typing import Any, Optional

SEAMFREE_ENV = "UNSLOTH_VIDEO_VAE_SEAMFREE_TILES"
COVERED = frozenset({"AutoencoderKLWan", "AutoencoderKLHunyuanVideo15"})
TILE_LATENTS = 32
OVERLAP_LATENTS = 16
STATS_ATTR = "_unsloth_video_seamfree_stats"


def disabled() -> bool:
    return (os.environ.get(SEAMFREE_ENV) or "").strip().lower() in ("0", "off", "false", "no")


def _hv15(vae: Any) -> bool:
    return type(vae).__name__ == "AutoencoderKLHunyuanVideo15"


def _ratio(vae: Any) -> int:
    return int(
        getattr(vae, "spatial_compression_ratio", 0)
        or getattr(vae.config, "scale_factor_spatial", 8)
    )


def _caller_tile(vae: Any) -> tuple[int, int]:
    """The tile (latents) the VAE's tiling attributes ask for now: stock, or a wider plan set by the caller."""
    if _hv15(vae):
        return int(vae.tile_latent_min_height), int(vae.tile_latent_min_width)
    ratio = _ratio(vae)
    return int(vae.tile_sample_min_height) // ratio, int(vae.tile_sample_min_width) // ratio


def tiles(vae: Any, height: int, width: int) -> tuple[int, int, list, list]:
    """(tile h, tile w, row starts, column starts) in latents."""
    from .diffusion_vae_tiling import tile_starts

    ch, cw = _caller_tile(vae)
    th = min(int(height), max(TILE_LATENTS, ch))
    tw = min(int(width), max(TILE_LATENTS, cw))
    return th, tw, tile_starts(height, th, OVERLAP_LATENTS), tile_starts(width, tw, OVERLAP_LATENTS)


def _untiled(vae: Any, z: Any) -> Any:
    """The VAE's own untiled decode of one tile, every frame."""
    prev = vae.use_tiling
    vae.use_tiling = False
    try:
        if _hv15(vae):
            return vae._decode(z)
        return vae._decode(z, return_dict = False)[0]
    finally:
        vae.use_tiling = prev


def tiled_decode(vae: Any, z: Any) -> Any:
    """Decode ``z`` (B, C, T, H, W) in floor-sized, edge-aligned tiles with the normalised blend."""
    import torch

    from .diffusion_vae_tiling import _cached_axis_weights

    height, width = int(z.shape[-2]), int(z.shape[-1])
    ratio = _ratio(vae)
    th, tw, hs, ws = tiles(vae, height, width)
    vae._unsloth_last_decode_tile = (th, tw)
    if len(hs) == 1 and len(ws) == 1:
        return _untiled(vae, z)
    wy = _cached_axis_weights(vae, hs, th, height, ratio, torch, z.device)
    wx = _cached_axis_weights(vae, ws, tw, width, ratio, torch, z.device)
    out, dtype = None, None
    for i, y in enumerate(hs):
        for j, x in enumerate(ws):
            tile = _untiled(vae, z[..., y : y + th, x : x + tw])
            if out is None:
                dtype = tile.dtype
                out = torch.zeros(
                    (*tile.shape[:-2], height * ratio, width * ratio),
                    dtype = torch.float32,
                    device = tile.device,
                )
            w = wy[i].view(-1, 1) * wx[j].view(1, -1)
            out[..., y * ratio : (y + th) * ratio, x * ratio : (x + tw) * ratio].add_(
                tile.float() * w
            )
            del tile
    dec = out.to(dtype)
    del out
    return dec


def install(vae: Any, logger: Any = None) -> bool:
    """Route ``vae``'s tiled decode through the seam-free tiles. Idempotent; False when not covered."""
    if vae is None or type(vae).__name__ not in COVERED or disabled():
        return False
    if getattr(vae, "_unsloth_video_seamfree", False):
        return True
    if not callable(getattr(vae, "tiled_decode", None)) or not callable(
        getattr(vae, "_decode", None)
    ):
        return False
    stock = vae.tiled_decode
    hv15 = _hv15(vae)

    def _tiled_decode(self: Any, z: Any, *args: Any, **kwargs: Any) -> Any:
        if disabled():
            return stock(z, *args, **kwargs)
        stats = self.__dict__.setdefault(STATS_ATTR, {"seamfree": 0, "oom_fallback": 0})
        try:
            dec = tiled_decode(self, z)
        except Exception as exc:  # noqa: BLE001
            from .video_vae_untiled import _is_oom
            if not _is_oom(exc):
                raise
            dec = None
        if dec is None:
            # outside the handler, so the failed decode's tensors are freed first
            _release(z)
            stats["oom_fallback"] += 1
            if logger is not None:
                logger.warning(
                    "video.vae_seamfree_tiles: %s ran out of memory in %s-latent tiles; this decode takes the stock tiles",
                    type(self).__name__,
                    "x".join(str(v) for v in self.__dict__.get("_unsloth_last_decode_tile", ())),
                )
            return stock(z, *args, **kwargs)
        stats["seamfree"] += 1
        if hv15:
            return dec
        return_dict = args[0] if args else kwargs.get("return_dict", True)
        if not return_dict:
            return (dec,)
        from diffusers.models.autoencoders.vae import DecoderOutput

        return DecoderOutput(sample = dec)

    vae._unsloth_video_seamfree_own = vae.__dict__.get("tiled_decode")
    vae.tiled_decode = types.MethodType(_tiled_decode, vae)
    vae._unsloth_video_seamfree = True
    if logger is not None:
        logger.info(
            "video.vae_seamfree_tiles: %s (%dx) decodes in >= %d-latent tiles with >= %d-latent overlaps instead of "
            "diffusers' 256 px tiles with 64 px blends",
            type(vae).__name__,
            _ratio(vae),
            TILE_LATENTS,
            OVERLAP_LATENTS,
        )
    return True


def uninstall(vae: Any) -> None:
    if not getattr(vae, "_unsloth_video_seamfree", False):
        return
    own: Optional[Any] = vae.__dict__.pop("_unsloth_video_seamfree_own", None)
    if own is None:
        vae.__dict__.pop("tiled_decode", None)
    else:
        vae.tiled_decode = own
    for name in ("_unsloth_last_decode_tile", "_unsloth_wide_weights", STATS_ATTR):
        vae.__dict__.pop(name, None)
    vae._unsloth_video_seamfree = False


def _release(z: Any) -> None:
    try:
        if getattr(z, "device", None) is not None and z.device.type == "cuda":
            import torch
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass
