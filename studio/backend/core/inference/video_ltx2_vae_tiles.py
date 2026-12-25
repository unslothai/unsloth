# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Seam-free LTX-2/2.3 VAE tiling: widest tiles that fit VRAM, spanning every frame (never
framewise); UNSLOTH_VIDEO_VAE_WIDE_TILES=0 reverts; UNSLOTH_VIDEO_VAE_UNTILED=0 keeps >=2 tiles."""

from __future__ import annotations

import os
import types
from typing import Any, Optional

from .diffusion_compiling import is_compiling as _thread_compiling
from .diffusion_vae_oom import clear_partial_decode
from .diffusion_vae_oom import free_first as oom_free_first
from .diffusion_vae_tiling import axis_weights as _axis_weights
from .video_vae_untiled import TIGHT_TILES_ATTR

WIDE_TILES_ENV = "UNSLOTH_VIDEO_VAE_WIDE_TILES"
# =0: the full-clip fp32 accumulator stays on the card
BANDED_OUTPUT_ENV = "UNSLOTH_LTX_VAE_BANDED_OUTPUT"
# =0: price the full-clip fp32 accumulator even when host bands run
BANDED_PRICE_ENV = "UNSLOTH_LTX_VAE_BANDED_PRICE"
# Budgeted multi-row decode without host bands: only the unfinished rows stay fp32 on the card. "0" = off.
DEVICE_STRIPS_ENV = "UNSLOTH_LTX_VAE_DEVICE_STRIPS"
# Budgeted one-row decode without host bands: columns wait in decoder precision, fp32 only after the last. "0" = off.
DEFER_COLUMNS_ENV = "UNSLOTH_LTX_VAE_DEFER_COLUMNS"
_HOST_RESERVE_BYTES = 4 * 2**30
# Headroom over the priced band peak: L4 / A100 ran up to 82 MiB over it (1920x1088x241 at 6 GiB free).
_BANDED_RESERVE_MARGIN_BYTES = 256 * 2**20

# Stock tile side: the smallest tile, so the tightest tier never needs more per tile than stock.
MIN_TILE_LATENTS = 16
OVERLAP_LATENTS = 8
MARGIN_LATENTS = 3
RAMP_LATENTS = 2

# Decode peak MiB per output frame x latent pixel (bf16, B200, 2.3 VAE): measured 0.102-0.105 stock, ~0.071 fused.
DECODE_MIB_PER_FRAME_LATENT = 0.11
DECODE_MIB_PER_FRAME_LATENT_FUSED = 0.075
# Measured 0.0391 (bf16), rounded up; excludes the chunk workspace, which admission_decode_mib adds.
DECODE_MIB_PER_FRAME_LATENT_CHUNKED = 0.04
# B200: 399-403 MiB at the 128 MiB budget (3.15 budgets); 11-14 conv_out input frames at the smallest (12).
CHUNK_WORKSPACE_BUDGETS = 3.15
CHUNK_WORKSPACE_FRAMES = 12
# Coefficients already sit ~5% over measured peaks; an OOM still retries in stock-size tiles.
_MARGIN = 1.05
_MARGIN_BYTES = 512 * 2**20
# Ryzen AI Max, Linux, 1280x704x121: two tiles took 8.5 to 8.7 GB with 9.1 estimated and ran out once with 9.3 GB free,
# three ran out once with 8.1 and never with 8.7 or more. This asks for 10.2 and 8.4 GB.
_MARGIN_TIGHT_POOL = 1.2
# Smallest batch x frames x tile latents that ran out of Metal memory: that size and larger are not tried again.
MPS_OOM_ATTR = "_unsloth_ltx2_mps_oom_work"
# Request admission prices the decode from measured peaks (MiB above the weights, per output frame x latent pixel):
# stock 0.1024 on the LTX-2.5 VAE (L4, 1280x704x121 at 16x16 and 16x19 tiles, the same on both); fused as the tile
# planner above (0.071 measured). Plus the live clip buffer the tile path keeps (fp32 when budgeted, else the decoder
# dtype), all times the headroom.
ADMISSION_MIB_PER_FRAME_LATENT = 0.1024
ADMISSION_HEADROOM = 1.15

_VAE_CLASSES = frozenset({"AutoencoderKLLTX2Video"})


def wide_tiles_disabled() -> bool:
    return (os.environ.get(WIDE_TILES_ENV) or "").strip().lower() in ("0", "off", "false", "no")


def _untiled_allowed() -> bool:
    from .video_vae_untiled import UNTILED_ENV
    return (os.environ.get(UNTILED_ENV) or "").strip().lower() not in ("0", "false", "no", "off")


def tile_starts(
    length: int,
    tile: int,
    overlap: Optional[int] = None,
) -> list[int]:
    """Evenly spread starts of the fewest tiles covering ``length`` with overlaps >= ``overlap``; last ends at length."""
    overlap = OVERLAP_LATENTS if overlap is None else overlap
    length, tile, overlap = int(length), int(tile), int(overlap)
    if length <= tile:
        return [0]
    if tile <= overlap or overlap < 0:
        raise ValueError(f"tile {tile} must exceed overlap {overlap}")
    count = -(-(length - overlap) // (tile - overlap))
    span = length - tile
    return [(i * span) // (count - 1) for i in range(count)]


def axis_weights(
    starts: list[int],
    tile: int,
    length: int,
    scale: int,
    torch: Any,
    device: Any,
    margin: Optional[int] = None,
    ramp: Optional[int] = None,
) -> list:
    """Per-tile fp32 weights along one axis summing to 1: 0 within ``margin`` of a shared edge, then a linear ``ramp``."""
    return _axis_weights(
        starts,
        tile,
        length,
        scale,
        torch,
        device,
        MARGIN_LATENTS if margin is None else margin,
        RAMP_LATENTS if ramp is None else ramp,
    )


_WEIGHTS_ATTR = "_unsloth_ltx2_tile_weights"


def _cached_weights(
    vae: Any, starts: list[int], tile: int, length: int, scale: int, torch: Any, device: Any
) -> list:
    """``axis_weights`` memoised per VAE (a repeat decode syncs no device)."""
    cache = vae.__dict__.setdefault(_WEIGHTS_ATTR, {}) if hasattr(vae, "__dict__") else {}
    key = (tuple(starts), int(tile), int(length), int(scale), str(device))
    hit = cache.get(key)
    if hit is None:
        if len(cache) >= 64:
            cache.clear()
        hit = cache[key] = axis_weights(starts, tile, length, scale, torch, device)
    return hit


def output_frames(vae: Any, latent_frames: int) -> int:
    ratio = int(getattr(vae, "temporal_compression_ratio", 8) or 8)
    return (max(1, int(latent_frames)) - 1) * ratio + 1


def frame_chunked(
    vae: Any,
    batch: Optional[int] = None,
    frames: Optional[int] = None,
    th: Optional[int] = None,
    tw: Optional[int] = None,
) -> bool:
    from .diffusion_vae_fused import LTX2_FRAME_CHUNK_ENV, lever_on

    decoder = getattr(vae, "decoder", None)
    if decoder is None or not lever_on(LTX2_FRAME_CHUNK_ENV):
        return False
    ups = [m for m in decoder.modules() if type(m).__name__ == "LTX2VideoUpsampler3d"]
    wrapped = bool(ups) and all(
        getattr(m.__dict__.get("forward"), "_unsloth_vae_fused", False)
        and not getattr(m, "_unsloth_vae_fused_failed", False)
        for m in ups
    )
    if not wrapped or frames is None or th is None or tw is None:
        return wrapped
    return _final_stage_chunks(vae, max(1, int(batch or 1)), int(frames), int(th), int(tw))


def _final_stage_chunks(vae: Any, batch: int, frames: int, th: int, tw: int) -> bool:
    """Whether ``ltx_chunk_frames`` splits the full-res stage; False if the budget is raised or geometry unreadable."""
    try:
        from .diffusion_vae_fused import _LTX2_CHUNK_MIB, ltx_chunk_budget_mib

        budget = ltx_chunk_budget_mib()
        if budget > _LTX2_CHUNK_MIB:
            return False
        kt, t, per_frame = _final_stage(vae, batch, frames, th, tw)
        step = max(kt, int(budget * 2**20) // max(1, per_frame))
        return kt >= 2 and step < t
    except Exception:  # noqa: BLE001
        return False


def _final_stage(vae: Any, batch: int, frames: int, th: int, tw: int) -> tuple[int, int, int]:
    decoder = vae.decoder
    conv = decoder.conv_out
    kernel = conv.kernel_size
    kt = int(kernel[0] if isinstance(kernel, (tuple, list)) else kernel)
    channels = int(conv.conv.in_channels)
    patch = max(1, int(getattr(decoder, "patch_size", 1) or 1))
    patch_t = max(1, int(getattr(decoder, "patch_size_t", 1) or 1))
    ratio = int(vae.spatial_compression_ratio)
    t = -(-max(1, frames) // patch_t)
    per_frame = batch * channels * (th * ratio // patch) * (tw * ratio // patch) * _itemsize(vae)
    return kt, t, per_frame


def chunk_workspace_mib(vae: Any, batch: int, frames: int, th: int, tw: int) -> float:
    from .diffusion_vae_fused import ltx_chunk_budget_mib

    _, t, per_frame = _final_stage(vae, batch, frames, th, tw)
    frames_mib = min(CHUNK_WORKSPACE_FRAMES, t) * per_frame / 2**20
    return max(CHUNK_WORKSPACE_BUDGETS * ltx_chunk_budget_mib(), frames_mib)


def tile_bytes(
    frames: int,
    th: int,
    tw: int,
    batch: int = 1,
    itemsize: int = 2,
    fused: bool = False,
    chunked: bool = False,
) -> int:
    """Estimated extra bytes of one decode of a (th, tw)-latent tile over ``frames`` output frames."""
    if fused:
        coef = DECODE_MIB_PER_FRAME_LATENT_CHUNKED if chunked else DECODE_MIB_PER_FRAME_LATENT_FUSED
    else:
        coef = DECODE_MIB_PER_FRAME_LATENT
    return int(coef * 2**20 * max(2, itemsize) / 2 * max(1, batch) * frames * th * tw)


def _axis_side(length: int, count: int) -> Optional[int]:
    """Smallest tile side (>= MIN_TILE_LATENTS) covering ``length`` in ``count`` tiles with the overlap."""
    if count == 1:
        return length
    side = max(MIN_TILE_LATENTS, -(-(length + (count - 1) * OVERLAP_LATENTS) // count))
    return side if side < length else None


def choose_tiles(
    height: int,
    width: int,
    fits: Any,
    allow_single: bool = True,
) -> tuple[int, int]:
    """Fewest-latent (h, w) tile (overlaps counted) that fits accepts; none: stock 16-latent."""
    floor = (min(MIN_TILE_LATENTS, height), min(MIN_TILE_LATENTS, width))
    best, best_cost = floor, None
    for nh in range(1, len(tile_starts(height, floor[0])) + 1):
        th = _axis_side(height, nh)
        if th is None:
            continue
        for nw in range(1, len(tile_starts(width, floor[1])) + 1):
            tw = _axis_side(width, nw)
            if (
                tw is None
                or (not allow_single and th == height and tw == width)
                or not fits(th, tw)
            ):
                continue
            n = len(tile_starts(height, th)) * len(tile_starts(width, tw))
            cost = (n * th * tw, n)
            if best_cost is None or cost < best_cost:
                best, best_cost = (th, tw), cost
    return best


def _free_bytes(device: Any) -> Optional[int]:
    from .video_vae_untiled import decode_free_bytes
    return decode_free_bytes(device)


def _itemsize(vae: Any) -> int:
    from .video_vae_untiled import _decoder_itemsize
    return _decoder_itemsize(vae)


def plan_tiles(
    vae: Any,
    z: Any,
    free: Optional[int] = None,
) -> tuple[int, int]:
    """The decode tile for ``z`` (B, C, T, H, W) given ``free`` bytes (read from the device when None)."""
    return _plan(vae, z, free)[0]


def _plan(
    vae: Any,
    z: Any,
    free: Optional[int] = None,
) -> tuple[tuple[int, int], bool]:
    """``(tile, budgeted)``; not budgeted (nothing fit) means no room was priced in for the fp32 accumulator."""
    batch, _, latent_frames, height, width = (int(x) for x in z.shape)
    device = getattr(z, "device", None)
    if free is None:
        free = _free_bytes(device)
        if free is not None and _is_mps(device):
            plan = _plan_shape(vae, batch, latent_frames, height, width, free, device = device)
            if plan == ((height, width), True):
                return plan
            from .video_vae_untiled import flushed_mps_free_bytes

            free = flushed_mps_free_bytes(device)
    return _plan_shape(vae, batch, latent_frames, height, width, free, device = device)


def banded_price_disabled() -> bool:
    return banded_output_disabled() or (os.environ.get(BANDED_PRICE_ENV) or "").strip().lower() in (
        "0",
        "off",
        "false",
        "no",
    )


def _expandable_segments_live() -> bool:
    try:
        import torch

        getter = getattr(torch._C, "_accelerator_getAllocatorSettings", None)
        if getter is not None:
            conf = str(getter() or "").replace(" ", "").lower()
            if "expandable_segments:" in conf:
                return "expandable_segments:true" in conf
        return bool(torch.cuda.memory._snapshot()["allocator_settings"]["expandable_segments"])
    except Exception:  # noqa: BLE001
        return False


def _banded_price(
    vae: Any,
    batch: int,
    latent_frames: int,
    height: int,
    width: int,
    ratio: int,
    itemsize: int,
    device: Any,
) -> bool:
    """Price one host band, not the clip: fixed segments fragment around it (L4 OOM at 1920x1088x241, 6 GiB)."""
    return (
        not banded_price_disabled()
        and _host_band_eligible(vae, batch, latent_frames, height, width, ratio, itemsize, device)
        and _expandable_segments_live()
    )


def _vae_device(vae: Any, device: Any = None) -> Any:
    if device is not None:
        try:
            import torch
            return torch.device(device) if not isinstance(device, torch.device) else device
        except Exception:  # noqa: BLE001
            return device
    dev = getattr(vae, "device", None)
    if dev is not None:
        return dev
    try:
        return next(vae.parameters()).device
    except Exception:  # noqa: BLE001
        return None


def _band_accum_and_handoff(
    batch: int, frames: int, height: int, width: int, th: int, tw: int, ratio: int, itemsize: int
) -> tuple[int, int]:
    hs = tile_starts(height, th)
    ws = tile_starts(width, tw)
    rows = len(hs) > 1
    starts, side, other = (hs, th, width) if rows else (ws, tw, height)
    per_row = batch * 3 * frames * other * ratio * ratio
    band = 4 * side * per_row
    if len(starts) <= 1:
        return band, band
    ov = max(side - (starts[i + 1] - starts[i]) for i in range(len(starts) - 1))
    done = max(starts[i + 1] - starts[i] for i in range(len(starts) - 1))
    handoff = (4 * side + itemsize * done + 4 * ov) * per_row
    final = band + itemsize * batch * 3 * frames * height * ratio * width * ratio
    return band, max(handoff, final)


def _is_mps(device: Any) -> bool:
    return str(getattr(device, "type", device) or "").split(":", 1)[0] == "mps"


def _device_margins(device: Any) -> tuple[float, int]:
    if not _is_mps(device):
        return _MARGIN, _MARGIN_BYTES
    # Metal convolutions hold workspace outside torch's allocator: the margins measured for the Wan decode.
    from .video_vae_seamfree_tiles import _MPS_MARGIN_BYTES, _mps_margin
    return _mps_margin(), _MPS_MARGIN_BYTES


def _plan_shape(
    vae: Any,
    batch: int,
    latent_frames: int,
    height: int,
    width: int,
    free: Optional[int],
    device: Any = None,
) -> tuple[tuple[int, int], bool]:
    """``_plan`` for a latent shape (no tensor): ``free`` bytes, None when unreadable."""
    frames = output_frames(vae, latent_frames)
    ratio = int(vae.spatial_compression_ratio)
    allow_single = _untiled_allowed()
    floor = (min(MIN_TILE_LATENTS, height), min(MIN_TILE_LATENTS, width))
    if free is None:
        return choose_tiles(height, width, lambda th, tw: False, allow_single), False
    itemsize = _itemsize(vae)
    fused = bool(getattr(vae, "_unsloth_vae_fused_installed", 0))
    chunked = fused and frame_chunked(vae)
    accum = 4 * batch * 3 * frames * height * ratio * width * ratio
    banded = _banded_price(vae, batch, latent_frames, height, width, ratio, itemsize, device)
    margin, margin_bytes = _device_margins(device)
    if getattr(vae, TIGHT_TILES_ATTR, False):
        margin = max(margin, _MARGIN_TIGHT_POOL)
    oom_work = getattr(vae, MPS_OOM_ATTR, float("inf"))

    def fits(th: int, tw: int) -> bool:
        if (th, tw) != floor and max(1, batch) * frames * th * tw >= oom_work:
            return False
        split = chunked and _final_stage_chunks(vae, batch, frames, th, tw)
        need = tile_bytes(frames, th, tw, batch, itemsize, fused, split) * margin + margin_bytes
        if th == height and tw == width:
            return need <= free
        if banded:
            band, handoff = _band_accum_and_handoff(
                batch, frames, height, width, th, tw, ratio, itemsize
            )
            return max(need + band, handoff) + _BANDED_RESERVE_MARGIN_BYTES <= free
        return need + accum <= free

    tile = choose_tiles(height, width, fits, allow_single)
    if banded and tile == floor:
        # Bands reach no wider tile: re-plan as full-clip (measured 1.5% faster than fp32 bands at the floor tile).
        banded = False
        tile = choose_tiles(height, width, fits, allow_single)
    return tile, fits(*tile)


def admission_decode_mib(
    vae: Any,
    *,
    width: int,
    height: int,
    frames: int,
    free_mib: Optional[int],
    batch: int = 1,
    device: Any = None,
) -> Optional[int]:
    """MiB above the weights a width x height x frames tiled decode peaks at with free_mib free,
    headroom included; None when not wide-tiled (not installed, tiling off, unreadable VAE)."""
    if (
        vae is None
        or not getattr(vae, "_unsloth_wide_tiles", False)
        or wide_tiles_disabled()
        or not getattr(vae, "use_tiling", False)
        or not _covered(vae)
        or free_mib is None
    ):
        return None
    try:
        ratio = int(vae.spatial_compression_ratio)
        t_ratio = int(getattr(vae, "temporal_compression_ratio", 8) or 8)
        lat_h, lat_w = int(height) // ratio, int(width) // ratio
        lat_f = (max(1, int(frames)) - 1) // t_ratio + 1
        if lat_h <= 0 or lat_w <= 0:
            return None
        batch = max(1, int(batch))
        dev = _vae_device(vae, device)
        (th, tw), budgeted = _plan_shape(
            vae, batch, lat_f, lat_h, lat_w, max(0, int(free_mib)) << 20, device = dev
        )
        out_frames = output_frames(vae, lat_f)
        itemsize = _itemsize(vae)
        # a fused module that failed once runs stock for good (diffusion_vae_fused._guard): price stock then
        fused = bool(getattr(vae, "_unsloth_vae_fused_installed", 0)) and not any(
            getattr(m, "_unsloth_vae_fused_failed", False) for m in vae.modules()
        )
        workspace = 0.0
        if not fused:
            coef = ADMISSION_MIB_PER_FRAME_LATENT
        elif frame_chunked(vae, batch, out_frames, th, tw):
            coef = DECODE_MIB_PER_FRAME_LATENT_CHUNKED
            workspace = chunk_workspace_mib(vae, batch, out_frames, th, tw)
        else:
            coef = DECODE_MIB_PER_FRAME_LATENT_FUSED
        work = coef * max(2, itemsize) / 2 * batch * out_frames * th * tw + workspace
        peak = work
        if (th, tw) != (lat_h, lat_w):
            banded = budgeted and _banded_price(
                vae, batch, lat_f, lat_h, lat_w, ratio, itemsize, dev
            )
            if banded:
                band, handoff = _band_accum_and_handoff(
                    batch, out_frames, lat_h, lat_w, th, tw, ratio, itemsize
                )
                peak = (
                    max(work + band / 2**20, handoff / 2**20) + _BANDED_RESERVE_MARGIN_BYTES / 2**20
                )
            else:
                # clip buffer: fp32 when the planner budgeted the tile, else decoder dtype
                clip = (
                    (4 if budgeted else itemsize)
                    * batch
                    * 3
                    * out_frames
                    * lat_h
                    * ratio
                    * lat_w
                    * ratio
                    / 2**20
                )
                peak = work + clip
        need = int(-(-(peak * ADMISSION_HEADROOM) // 1))
        # a tile the planner budgeted fits its own (margined) pricing in ``free_mib``: never refuse it here
        return min(need, max(0, int(free_mib))) if budgeted else need
    except Exception:  # noqa: BLE001 -- unpriced: the caller keeps its flat estimate
        return None


def banded_output_disabled() -> bool:
    return (os.environ.get(BANDED_OUTPUT_ENV) or "").strip().lower() in ("0", "off", "false", "no")


def _host_band_eligible(
    vae: Any,
    batch: int,
    latent_frames: int,
    height: int,
    width: int,
    ratio: int,
    itemsize: int,
    device: Any,
) -> bool:
    """Discrete NVIDIA card only, with host RAM for the clip above a reserve."""
    if banded_output_disabled() or getattr(device, "type", None) != "cuda":
        return False
    import torch

    from .rocm_bf16 import is_rocm_torch

    if is_rocm_torch(torch):
        return False
    from .host_pinning import device_is_integrated

    if device_is_integrated(device):
        return False
    need = batch * 3 * output_frames(vae, latent_frames) * height * ratio * width * ratio * itemsize
    try:
        from .diffusion_memory import _available_system_memory_mib
        avail = _available_system_memory_mib()
    except Exception:  # noqa: BLE001 - unreadable host RAM: keep the device accumulator
        return False
    return avail is not None and need + _HOST_RESERVE_BYTES <= int(avail) * 2**20


def _host_band_output(vae: Any, z: Any, ratio: int, itemsize: int) -> bool:
    batch, _, latent_frames, height, width = (int(x) for x in z.shape)
    return _host_band_eligible(
        vae, batch, latent_frames, height, width, ratio, itemsize, getattr(z, "device", None)
    )


def _to_host(
    chunk: Any,
    torch: Any,
    stream: Any = None,
) -> Any:
    """Contiguous pinned-RAM copy (one DMA), pageable if pinning is refused; overlaps the next decode on ``stream``."""
    try:
        host = torch.empty(chunk.shape, dtype = chunk.dtype, pin_memory = True)
    except Exception:  # noqa: BLE001 - pinned allocation refused (e.g. Windows limits)
        host = torch.empty(chunk.shape, dtype = chunk.dtype)
    if stream is None:
        return host.copy_(chunk, non_blocking = True)
    stream.wait_stream(torch.cuda.current_stream(chunk.device))
    with torch.cuda.stream(stream):
        host.copy_(chunk, non_blocking = True)
    chunk.record_stream(stream)  # its memory is not reused before the copy has read it
    return host


def _decode_bands(
    vae: Any,
    z: Any,
    temb: Any,
    causal: Any,
    th: int,
    tw: int,
    hs: list,
    ws: list,
    wy: list,
    wx: list,
) -> Any:
    """``_decode_tiles``'s math with one band on the card; done bands wait in host RAM, the last stays on the card."""
    import torch

    _, _, _, height, width = (int(x) for x in z.shape)
    ratio = int(vae.spatial_compression_ratio)
    rows = len(hs) > 1
    axis, side, starts = (-2, th, hs) if rows else (-1, tw, ws)
    done_bands, band, carry, copy = [], None, None, None
    for b, s in enumerate(starts):
        for i, j in [(b, j) for j in range(len(ws))] if rows else [(0, b)]:
            y, x = hs[i], ws[j]
            tile = vae.decoder(z[:, :, :, y : y + th, x : x + tw], temb, causal = causal)
            if b == 0 and band is None:
                lead, device, dtype = tuple(tile.shape[:3]), tile.device, tile.dtype
            if band is None:
                # Made after the band's first tile decodes: only the carried overlap is live during that decode.
                shape = (
                    (*lead, side * ratio, width * ratio)
                    if rows
                    else (*lead, height * ratio, side * ratio)
                )
                band = torch.zeros(shape, dtype = torch.float32, device = device)
                if carry is not None:
                    band.narrow(axis, 0, carry.shape[axis]).copy_(carry)
                    carry = None
            w = wy[i].view(-1, 1) * wx[j].view(1, -1)
            y0, x0 = (0, x * ratio) if rows else (y * ratio, 0)
            band[..., y0 : y0 + th * ratio, x0 : x0 + tw * ratio].addcmul_(tile.float(), w)
            del tile
        lo, hi = s * ratio, (s + side) * ratio
        if b + 1 == len(starts):
            # The last band never leaves the card: no decode follows it, so it cannot raise the peak.
            dec = torch.empty((*lead, height * ratio, width * ratio), dtype = dtype, device = device)
            dec.narrow(axis, lo, hi - lo).copy_(band)
            del band
            if copy is not None:
                torch.cuda.current_stream(device).wait_stream(copy)
            for start, host in done_bands:
                dec.narrow(axis, start, host.shape[axis]).copy_(host, non_blocking = True)
            return dec
        if copy is None and device.type == "cuda":
            copy = torch.cuda.Stream(device)
        done = starts[b + 1] * ratio - lo
        chunk = band.narrow(axis, 0, done).to(dtype).contiguous()
        done_bands.append((lo, _to_host(chunk, torch, copy)))
        del chunk
        carry = band.narrow(axis, done, hi - lo - done).clone()
        band = None


class _DeviceStrips:
    """Split at every row boundary so only the active tile row needs fp32 storage."""

    def __init__(self, tile: Any, hs: list, th: int, width: int, ratio: int):
        self.width = width * ratio
        edges = sorted({v * ratio for y in hs for v in (y, y + th)})
        self.spans = list(zip(edges, edges[1:]))
        self.open = {}
        self.done = []
        self.dtype = tile.dtype

    def add(self, tile: Any, w: Any, y: int, x: int) -> None:
        import torch
        for lo, hi in self.spans:
            if lo < y or hi > y + tile.shape[-2]:
                continue
            if lo not in self.open:
                self.open[lo] = tile.new_zeros(
                    (*tile.shape[:3], hi - lo, self.width), dtype = torch.float32
                )
            rows = slice(lo - y, hi - y)
            self.open[lo][..., x : x + tile.shape[-1]].addcmul_(tile[..., rows, :].float(), w[rows])

    def finish(self, stop: int) -> None:
        for lo, hi in self.spans:
            if hi <= stop and lo in self.open:
                self.done.append(self.open.pop(lo).to(self.dtype))


def _blend_columns(
    first: Any, vae: Any, z: Any, temb: Any, causal: Any, tw: int, ws: list, wy: list, wx: list
) -> Any:
    """Keep the one-row grid's columns in decoder precision; blend in fp32 only after the last decoder call."""
    import torch

    tiles = [first]
    for x in ws[1:]:
        tiles.append(vae.decoder(z[..., x : x + tw], temb, causal = causal))
    ratio = int(vae.spatial_compression_ratio)
    frames = first.shape[2]
    weights = [wy[0].view(-1, 1) * col.view(1, -1) for col in wx]
    result = first.new_empty((*first.shape[:-1], z.shape[-1] * ratio))
    # fp32 workspace bounded to one frame slab: same per-pixel addcmul order as the full accumulator.
    step = min(8, frames // 12)
    for start in range(0, frames, step):
        dst = result[:, :, start : start + step]
        slab = torch.zeros_like(dst, dtype = torch.float32)
        for x, tile, weight in zip(ws, tiles, weights):
            slab[..., x * ratio : (x + tw) * ratio].addcmul_(
                tile[:, :, start : start + step].float(), weight
            )
        dst.copy_(slab)
        del slab
    return result


def _decode_tiles(
    vae: Any,
    z: Any,
    temb: Any,
    causal: Any,
    th: int,
    tw: int,
    fp32_accum: bool = True,
) -> Any:
    import torch

    _, _, _, height, width = z.shape
    ratio = int(vae.spatial_compression_ratio)
    hs, ws = tile_starts(height, th), tile_starts(width, tw)
    if len(hs) == 1 and len(ws) == 1:
        return vae.decoder(z, temb, causal = causal)
    wy = _cached_weights(vae, hs, th, height, ratio, torch, z.device)
    wx = _cached_weights(vae, ws, tw, width, ratio, torch, z.device)
    if fp32_accum and _host_band_output(vae, z, ratio, _itemsize(vae)):
        return _decode_bands(vae, z, temb, causal, th, tw, hs, ws, wy, wx)
    out, dtype = None, None
    for i, y in enumerate(hs):
        for j, x in enumerate(ws):
            tile = vae.decoder(z[:, :, :, y : y + th, x : x + tw], temb, causal = causal)
            if out is None:
                dtype = tile.dtype
                # One tile row cannot use device strips: retain the columns (at most 1.6 clip widths) instead.
                if (
                    fp32_accum
                    and len(hs) == 1
                    and not _thread_compiling()
                    and os.environ.get(DEFER_COLUMNS_ENV, "").strip() != "0"
                    and not torch.is_grad_enabled()
                    and tile.device.type in ("cpu", "cuda", "mps")
                    and dtype in (torch.float16, torch.bfloat16)
                    and len(ws) * tw * 5 <= width * 8
                    and tile.shape[2] >= 17
                ):
                    return _blend_columns(tile, vae, z, temb, causal, tw, ws, wy, wx)
                # Unbudgeted (nothing fit): accumulate in the tile dtype, else the fp32 buffer exceeds stock's peak.
                strips = (
                    fp32_accum
                    and len(hs) > 1
                    and tile.device.type in ("cpu", "cuda", "mps")
                    and dtype in (torch.bfloat16, torch.float16)
                    and not _thread_compiling()
                    and os.environ.get(DEVICE_STRIPS_ENV, "").strip() != "0"
                )
                if strips:
                    out = _DeviceStrips(tile, hs, th, width, ratio)
                else:
                    out = torch.zeros(
                        (*tile.shape[:3], height * ratio, width * ratio),
                        dtype = torch.float32 if fp32_accum else dtype,
                        device = tile.device,
                    )
            w = wy[i].view(-1, 1) * wx[j].view(1, -1)
            if strips:
                out.add(tile, w, y * ratio, x * ratio)
            else:
                out[..., y * ratio : (y + th) * ratio, x * ratio : (x + tw) * ratio].addcmul_(
                    tile.float() if fp32_accum else tile, w
                )
            del tile
        if strips:
            out.finish((hs[i + 1] if i + 1 < len(hs) else height) * ratio)
    if strips:
        return torch.cat(out.done, dim = -2)
    dec = out.to(dtype)
    del out
    return dec


def tiled_decode(
    vae: Any,
    z: Any,
    temb: Any = None,
    causal: Any = None,
    return_dict: bool = True,
) -> Any:
    """Decode ``z`` in the tiles ``plan_tiles`` picks; on OOM, once more in the stock-size 16-latent tiles."""
    from diffusers.models.autoencoders.vae import DecoderOutput

    from .video_vae_untiled import _is_oom  # CPU allocator refusals too: tiles plan from host RAM

    (th, tw), budgeted = _plan(vae, z)
    floor = (min(MIN_TILE_LATENTS, int(z.shape[-2])), min(MIN_TILE_LATENTS, int(z.shape[-1])))
    stats = vae.__dict__.setdefault(
        "_unsloth_wide_tiles_stats", {"untiled": 0, "tiled": 0, "oom_fallback": 0}
    )
    vae._unsloth_last_decode_tile = (th, tw)

    def attempt(h: int, w: int, fp32: bool) -> Any:
        try:
            return _decode_tiles(vae, z, temb, causal, h, w, fp32)
        except Exception as exc:  # noqa: BLE001
            if (
                (h, w) != floor
                or _thread_compiling()
                or not _is_oom(exc)
                or not getattr(vae, "_unsloth_vae_fused_installed", 0)
                or not frame_chunked(vae)
            ):
                raise
            import torch

            from .diffusion_vae_fused import _count, ltx_chunk_budget_mib, ltx_minimum_chunks

            if torch.is_grad_enabled() or ltx_chunk_budget_mib() * 2**20 < 1:
                raise
            if z.is_cuda:
                with torch.cuda.device(z.device):
                    if torch.cuda.is_current_stream_capturing():
                        raise
        # The failed attempt's traceback is gone. Keep the same tiles, overlaps and accumulator dtype.
        clear_partial_decode(vae, z)
        torch.cuda.empty_cache()
        _count("ltx2_floor_min_chunks")
        with ltx_minimum_chunks():
            return _decode_tiles(vae, z, temb, causal, h, w, fp32)

    failed = False
    try:
        dec = attempt(th, tw, budgeted)
    except Exception as exc:  # noqa: BLE001
        if (th, tw) == floor or not _is_oom(exc):
            raise
        failed = True
    if failed and oom_free_first(vae, z):
        # the OOM retry freed the card (rest of the pipeline off it): the same tiles again before the floor tile
        failed = False
        clear_partial_decode(vae, z)  # the failed attempt's causal state goes before any retry
        try:
            dec = _decode_tiles(vae, z, temb, causal, th, tw, budgeted)
        except Exception as exc:  # noqa: BLE001
            if not _is_oom(exc):
                raise
            failed = True
    if failed:
        # Retried outside the handler so the failed attempt's tensors (held by the traceback) are gone first.
        import torch

        stats["oom_fallback"] += 1
        if _is_mps(getattr(z, "device", None)):
            work = max(1, int(z.shape[0])) * output_frames(vae, int(z.shape[2])) * th * tw
            vae.__dict__[MPS_OOM_ATTR] = min(work, vae.__dict__.get(MPS_OOM_ATTR, work))
        clear_partial_decode(vae, z)
        torch.cuda.empty_cache()
        th, tw = floor
        vae._unsloth_last_decode_tile = floor
        dec = attempt(th, tw, False)
    stats["untiled" if (th, tw) == tuple(int(x) for x in z.shape[-2:]) else "tiled"] += 1
    if not return_dict:
        return (dec,)
    return DecoderOutput(sample = dec)


def _covered(vae: Any) -> bool:
    if vae is None or type(vae).__name__ not in _VAE_CLASSES:
        return False
    try:
        ratio = int(vae.spatial_compression_ratio)
    except (AttributeError, TypeError, ValueError):
        return False
    return ratio == 32 and callable(getattr(vae, "decoder", None)) and hasattr(vae, "use_tiling")


def install(vae: Any, logger: Any = None) -> bool:
    """Route ``vae``'s tiled decode through tiles sized to the free VRAM. Idempotent; False when not covered."""
    if not _covered(vae) or wide_tiles_disabled():
        return False
    if getattr(vae, "_unsloth_wide_tiles", False):
        return True
    stock = vae.tiled_decode

    def _tiled_decode(
        self: Any,
        z: Any,
        temb: Any = None,
        causal: Any = None,
        return_dict: bool = True,
    ) -> Any:
        if wide_tiles_disabled():
            return stock(z, temb, causal = causal, return_dict = return_dict)
        return tiled_decode(self, z, temb, causal = causal, return_dict = return_dict)

    vae._unsloth_wide_tiles_own = vae.__dict__.get("tiled_decode")
    vae.tiled_decode = types.MethodType(_tiled_decode, vae)
    vae._unsloth_wide_tiles = True
    if logger is not None:
        logger.info(
            "video.vae_wide_tiles: %s decodes in tiles sized to free VRAM (>= %d latents, %d-latent overlaps)",
            type(vae).__name__,
            MIN_TILE_LATENTS,
            OVERLAP_LATENTS,
        )
    return True


def uninstall(vae: Any) -> None:
    if not getattr(vae, "_unsloth_wide_tiles", False):
        return
    own = vae.__dict__.pop("_unsloth_wide_tiles_own", None)
    if own is None:
        vae.__dict__.pop("tiled_decode", None)
    else:
        vae.tiled_decode = own
    vae.__dict__.pop("_unsloth_last_decode_tile", None)
    vae.__dict__.pop(_WEIGHTS_ATTR, None)
    vae.__dict__.pop(MPS_OOM_ATTR, None)
    vae._unsloth_wide_tiles = False
