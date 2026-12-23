# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Seam-free tiled decode for Wan-lineage and HunyuanVideo-1.5 VAEs: image-VAE tile floor; stock 256 px tiles seam."""

from __future__ import annotations

import os
import types
from typing import Any, Optional

SEAMFREE_ENV = "UNSLOTH_VIDEO_VAE_SEAMFREE_TILES"
COVERED = frozenset({"AutoencoderKLWan", "AutoencoderKLHunyuanVideo15"})
# (tile, overlap, margin, ramp) latents: the image VAEs' floor. Under sequential offload a 16x VAE keeps diffusers'
# 256 px tile instead (32 latents there raised the low-VRAM decode peak), at the same pixel overlap and blend.
GEOMETRY_LATENTS = (32, 16, 4, 8)
LOW_MEMORY_GEOMETRY_PX = (256, 128, 32, 64)
LOW_MEMORY_ATTR = "_unsloth_video_seamfree_low_memory"
STATS_ATTR = "_unsloth_video_seamfree_stats"
# "0": try the HunyuanVideo-1.5 floor tile even when its priced decode cannot fit.
PRICE_ENV = "UNSLOTH_VIDEO_VAE_SEAMFREE_PRICE"
# HunyuanVideo-1.5 decodes all frames of a tile at once; its last up block keeps >= 3 full-resolution activations live.
HV15_LIVE_FULL_RES = 3
# Smallest batch x latent pixels whose MPS untiled decode ran out of memory: that size and larger take the tiles.
MPS_OOM_ATTR = "_unsloth_video_mps_untiled_oom_px"
# Apple MPS: a Wan decode whose peak fits runs untiled (seam-free and fastest there); "0" keeps the tiles.
MPS_UNTILED_ENV = "UNSLOTH_VIDEO_VAE_MPS_UNTILED"
# fp32 untiled peak per latent pixel on an M5 Max; the causal decode makes it independent of frame count.
_MPS_UNTILED_BYTES_PER_LATENT_PIXEL = {8: 1.5 * 2**20, 16: 6 * 2**20}
# Headroom x the estimate: torch 2.14's Metal convolutions hold far more outside the allocator than 2.15's.
_MPS_MARGIN = 1.25
_MPS_MARGIN_TORCH_214 = 3.0
_MPS_MARGIN_BYTES = 2 * 2**30


def disabled() -> bool:
    return (os.environ.get(SEAMFREE_ENV) or "").strip().lower() in ("0", "off", "false", "no")


def _price_enabled() -> bool:
    return (os.environ.get(PRICE_ENV) or "").strip().lower() not in ("0", "off", "false", "no")


def _device_free_bytes(device: Any) -> Optional[int]:
    from .video_vae_untiled import decode_free_bytes
    return decode_free_bytes(device)


def _hv15(vae: Any) -> bool:
    return type(vae).__name__ == "AutoencoderKLHunyuanVideo15"


def _ratio(vae: Any) -> int:
    return int(
        getattr(vae, "spatial_compression_ratio", 0)
        or getattr(vae.config, "scale_factor_spatial", 8)
    )


def _caller_tile(vae: Any) -> tuple[int, int]:
    if _hv15(vae):
        return int(vae.tile_latent_min_height), int(vae.tile_latent_min_width)
    ratio = _ratio(vae)
    return int(vae.tile_sample_min_height) // ratio, int(vae.tile_sample_min_width) // ratio


def geometry(vae: Any) -> tuple[int, int, int, int]:
    if not vae.__dict__.get(LOW_MEMORY_ATTR, False):
        return GEOMETRY_LATENTS
    ratio = _ratio(vae)
    return tuple(max(1, px // ratio) for px in LOW_MEMORY_GEOMETRY_PX)


def tiles(vae: Any, height: int, width: int) -> tuple[int, int, list, list]:
    from .diffusion_vae_tiling import tile_starts

    floor, overlap, _, _ = geometry(vae)
    ch, cw = _caller_tile(vae)
    th = min(int(height), max(floor, ch))
    tw = min(int(width), max(floor, cw))
    return th, tw, tile_starts(height, th, overlap), tile_starts(width, tw, overlap)


def hv15_tile_bytes(vae: Any, z: Any, th: int, tw: int) -> Optional[int]:
    """Lower bound of HunyuanVideo-1.5's decoder peak for one ``th`` x ``tw``-latent tile of ``z``; None if unreadable."""
    try:
        from .video_vae_untiled import _decoder_itemsize

        channels = int(vae.decoder.conv_out.conv.in_channels)
        temporal = int(getattr(vae.config, "temporal_compression_ratio", 4) or 4)
        frames = (int(z.shape[2]) - 1) * temporal + 1
        ratio = _ratio(vae)
        itemsize = _decoder_itemsize(vae)
    except Exception:  # noqa: BLE001
        return None
    return (
        HV15_LIVE_FULL_RES
        * max(1, int(z.shape[0]))
        * channels
        * frames
        * (int(th) * ratio)
        * (int(tw) * ratio)
        * itemsize
    )


def floor_tile_cannot_fit(vae: Any, z: Any) -> bool:
    """HunyuanVideo-1.5 floor tile larger than the stock tile whose lower-bound peak exceeds free memory (it would OOM)."""
    if not _hv15(vae) or not _price_enabled():
        return False
    height, width = int(z.shape[-2]), int(z.shape[-1])
    th, tw, _, _ = tiles(vae, height, width)
    ch, cw = _caller_tile(vae)
    if th * tw <= min(ch, height) * min(cw, width):
        return False
    need = hv15_tile_bytes(vae, z, th, tw)
    if need is None:
        return False
    free = _device_free_bytes(getattr(z, "device", None))
    if free is not None and need > free and _device_type(z) == "mps":
        from .video_vae_untiled import flushed_mps_free_bytes
        free = flushed_mps_free_bytes(z.device)
    return free is not None and need > free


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


def _device_type(z: Any) -> str:
    return str(getattr(getattr(z, "device", None), "type", ""))


def _mps_free_bytes() -> int:
    import torch
    return int(torch.mps.recommended_max_memory()) - int(torch.mps.driver_allocated_memory())


def _mps_margin() -> float:
    import torch

    from .video_vae_mps_pertap import torch_version_tuple
    return (
        _MPS_MARGIN if torch_version_tuple(torch.__version__) >= (2, 15) else _MPS_MARGIN_TORCH_214
    )


def _mps_untiled_fits(vae: Any, z: Any) -> bool:
    if (os.environ.get(MPS_UNTILED_ENV) or "").strip().lower() in ("0", "off", "false", "no"):
        return False
    if _hv15(vae) or vae.__dict__.get(LOW_MEMORY_ATTR, False) or _device_type(z) != "mps":
        return False
    coef = _MPS_UNTILED_BYTES_PER_LATENT_PIXEL.get(_ratio(vae))
    if coef is None or z.dim() != 5:
        return False
    batch, _, frames, height, width = (int(v) for v in z.shape)
    if batch * height * width >= vae.__dict__.get(MPS_OOM_ATTR, float("inf")):
        return False
    ratio = _ratio(vae)
    itemsize = max(2, int(z.element_size()))
    output = batch * 3 * ((frames - 1) * 4 + 1) * height * ratio * width * ratio * 4
    need = int(coef * itemsize / 4 * batch * height * width + output)
    from .diffusion_gguf_dense_cache import release_kept

    want = need * _mps_margin() + _MPS_MARGIN_BYTES
    try:
        # A GGUF DiT's kept dense weights must not turn an untiled decode into a tiled one (different pixels).
        return want <= _mps_free_bytes() or (
            release_kept("the untiled video decode needs the memory") > 0
            and want <= _mps_free_bytes()
        )
    except Exception:  # noqa: BLE001 - unreadable: keep the tiles
        return False


def tiled_decode(vae: Any, z: Any) -> Any:
    import torch

    from .diffusion_vae_tiling import _cached_axis_weights

    height, width = int(z.shape[-2]), int(z.shape[-1])
    ratio = _ratio(vae)
    th, tw, hs, ws = tiles(vae, height, width)
    vae._unsloth_last_decode_tile = (th, tw)
    if len(hs) == 1 and len(ws) == 1:
        return _untiled(vae, z)
    _, _, margin, ramp = geometry(vae)
    wy = _cached_axis_weights(vae, hs, th, height, ratio, torch, z.device, margin, ramp)
    wx = _cached_axis_weights(vae, ws, tw, width, ratio, torch, z.device, margin, ramp)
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


def _mps_untiled(vae: Any, z: Any, stats: dict) -> Optional[Any]:
    """Untiled decode on MPS when it fits, else None; an OOM frees the partial decode first."""
    if not _mps_untiled_fits(vae, z):
        return None
    try:
        dec = _untiled(vae, z)
    except Exception as exc:  # noqa: BLE001
        from .video_vae_untiled import _is_oom
        if not _is_oom(exc):
            raise
        dec = None
    if dec is None:
        from .diffusion_vae_oom import clear_partial_decode

        clear_partial_decode(vae, z)
        px = int(z.shape[0]) * int(z.shape[-2]) * int(z.shape[-1])
        vae.__dict__[MPS_OOM_ATTR] = min(px, vae.__dict__.get(MPS_OOM_ATTR, px))
        stats["mps_untiled_oom"] = stats.get("mps_untiled_oom", 0) + 1
        return None
    stats["mps_untiled"] = stats.get("mps_untiled", 0) + 1
    return dec


def install(
    vae: Any,
    logger: Any = None,
    low_memory: bool = False,
) -> bool:
    if vae is None or type(vae).__name__ not in COVERED or disabled():
        return False
    if getattr(vae, "_unsloth_video_seamfree", False):
        vae.__dict__[LOW_MEMORY_ATTR] = bool(low_memory)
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
        stats = self.__dict__.setdefault(
            STATS_ATTR, {"seamfree": 0, "oom_fallback": 0, "priced_stock": 0}
        )
        if floor_tile_cannot_fit(self, z):
            stats["priced_stock"] = stats.get("priced_stock", 0) + 1
            if logger is not None:
                logger.info(
                    "video.vae_seamfree_tiles: %s %s-latent tiles of %d latent frames cannot fit in free memory; this "
                    "decode takes the stock tiles",
                    type(self).__name__,
                    "x".join(str(v) for v in tiles(self, int(z.shape[-2]), int(z.shape[-1]))[:2]),
                    int(z.shape[2]),
                )
            return stock(z, *args, **kwargs)
        dec = _mps_untiled(self, z, stats)
        if dec is not None:
            return _wrap(dec, args, kwargs)
        try:
            dec = tiled_decode(self, z)
        except Exception as exc:  # noqa: BLE001
            from .video_vae_untiled import _is_oom
            if not _is_oom(exc):
                raise
            dec = None
        if dec is None:
            # outside the handler, so the failed decode's tensors are freed first
            from .diffusion_vae_oom import clear_partial_decode

            clear_partial_decode(self, z)
            stats["oom_fallback"] += 1
            if logger is not None:
                logger.warning(
                    "video.vae_seamfree_tiles: %s ran out of memory in %s-latent tiles; this decode takes the stock tiles",
                    type(self).__name__,
                    "x".join(str(v) for v in self.__dict__.get("_unsloth_last_decode_tile", ())),
                )
            return stock(z, *args, **kwargs)
        stats["seamfree"] += 1
        return _wrap(dec, args, kwargs)

    def _wrap(dec: Any, args: tuple, kwargs: dict) -> Any:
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
    vae.__dict__[LOW_MEMORY_ATTR] = bool(low_memory)
    if logger is not None:
        logger.info(
            "video.vae_seamfree_tiles: %s (%dx) decodes in >= %d-latent tiles with >= %d-latent overlaps and a "
            "normalised blend instead of diffusers' 64 px linear blends",
            type(vae).__name__,
            _ratio(vae),
            *geometry(vae)[:2],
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
    for name in (
        "_unsloth_last_decode_tile",
        "_unsloth_wide_weights",
        STATS_ATTR,
        LOW_MEMORY_ATTR,
        MPS_OOM_ATTR,
    ):
        vae.__dict__.pop(name, None)
    vae._unsloth_video_seamfree = False
