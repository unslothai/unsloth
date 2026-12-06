# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Decode a resident video VAE untiled per call when its estimated peak fits in free memory; tiled otherwise or on OOM."""

from __future__ import annotations

import os
from typing import Any, Optional

from .family_profile import profile_table as _profile_table

UNTILED_ENV = "UNSLOTH_VIDEO_VAE_UNTILED"

# Untiled peak per family: causal Wan costs per latent pixel plus RGB output; LTX-2 / 2.3 / 2.5 hold
# every frame: per output frame x latent pixel plus temporal scale.
_UNTILED = _profile_table("untiled_vae")
_BYTES_PER_LATENT_PIXEL = {
    name: m.bytes_per_latent_pixel
    for name, m in _UNTILED.items()
    if m.bytes_per_latent_pixel is not None
}
_OUTPUT_SCALE = {name: m.output_scale for name, m in _UNTILED.items() if m.output_scale is not None}
_BYTES_PER_FRAME_LATENT_PIXEL = {
    name: m.bytes_per_frame_latent_pixel
    for name, m in _UNTILED.items()
    if m.bytes_per_frame_latent_pixel is not None
}
_TEMPORAL_SCALE = {
    name: m.temporal_scale for name, m in _UNTILED.items() if m.temporal_scale is not None
}
_MARGIN = 1.25
_OOM = object()
_MARGIN_BYTES = 2 * 2**30


def _enabled() -> bool:
    return os.environ.get(UNTILED_ENV, "").strip().lower() not in ("0", "false", "no", "off")


def untiled_decode_bytes(
    family: str,
    latent_shape: tuple,
    itemsize: int = 2,
) -> Optional[int]:
    """Extra bytes of an untiled decode of ``latent_shape`` (B, C, T, h, w), or None if unmeasured."""
    if len(latent_shape) != 5:
        return None
    batch, _, latent_frames, height, width = (int(x) for x in latent_shape)
    batch, itemsize = max(1, batch), max(2, itemsize)
    per_frame = _BYTES_PER_FRAME_LATENT_PIXEL.get(family)
    if per_frame is not None:
        frames = (max(1, latent_frames) - 1) * _TEMPORAL_SCALE[family] + 1
        return int(per_frame * itemsize / 2 * batch * frames * height * width)
    coef = _BYTES_PER_LATENT_PIXEL.get(family)
    if coef is None:
        return None
    spatial, temporal = _OUTPUT_SCALE[family]
    frames = (max(1, latent_frames) - 1) * temporal + 1
    output = 2 * batch * 3 * frames * height * spatial * width * spatial * itemsize
    return int(coef * itemsize / 2 * batch * height * width + output)


# Wan pairs two latent frames per decoder call when they fit, but only on NVIDIA sm80+ (T4 sm75 was
# 11% slower); "0" disables it, "force" also pairs on CPU, ROCm, sm < 80.
PAIR_FRAMES_ENV = "UNSLOTH_VIDEO_VAE_WAN_PAIR_FRAMES"
_PAIR_LAYER = "wan_pair_frames"
_PAIR_ATTR = "_unsloth_wan_pair_frames"
_PAIR_MIN_CAPABILITY = (8, 0)


def _pair_frames_enabled(device: Any = None) -> bool:
    raw = os.environ.get(PAIR_FRAMES_ENV, "").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return False
    if raw == "force":
        return True
    if getattr(device, "type", device) != "cuda":
        return False
    try:
        import torch

        from .rocm_bf16 import is_rocm_torch

        if is_rocm_torch(torch):
            return False
        return tuple(torch.cuda.get_device_capability(device)) >= _PAIR_MIN_CAPABILITY
    except Exception:  # noqa: BLE001
        return False


def pair_frames_extra_bytes(
    family: str,
    latent_shape: tuple,
    itemsize: int = 2,
) -> Optional[int]:
    """Second frame's extra peak per call: per-latent-pixel term; None if the family has none."""
    coef = _BYTES_PER_LATENT_PIXEL.get(family)
    if coef is None or len(latent_shape) != 5:
        return None
    batch, _, _, height, width = (int(x) for x in latent_shape)
    return int(coef * max(2, itemsize) / 2 * max(1, batch) * height * width)


def _install_pair_layer(vae: Any) -> bool:
    """A ``_decode`` layer that runs :func:`wan_paired_decode` while the gate holds the pair flag on an untiled decode."""
    from . import decode_layers  # noqa: PLC0415

    if decode_layers.find(vae, "_decode", _PAIR_LAYER) is not None:
        return True
    try:
        from . import diffusion_vae_fused  # noqa: PLC0415
    except Exception:  # noqa: BLE001
        return False
    if not diffusion_vae_fused.wan_pair_decode_ok(vae):
        return False

    def make(inner: Any, layer: Any) -> Any:
        def _decode(z: Any, *args: Any, **kwargs: Any) -> Any:
            if (
                vae.__dict__.get(_PAIR_ATTR)
                and not getattr(vae, "use_tiling", False)
                and getattr(z, "dim", lambda: 0)() == 5
                and len(args) + len(kwargs) <= 1
                and set(kwargs) <= {"return_dict"}
            ):
                return_dict = args[0] if args else kwargs.get("return_dict", True)
                return diffusion_vae_fused.wan_paired_decode(vae, z, return_dict)
            return inner(z, *args, **kwargs)

        return _decode

    decode_layers.wrap(vae, "_decode", _PAIR_LAYER, make)
    return True


# When untiled does not fit, decode the fewest tiles that fit at the stock overlap (stock Wan: 28 tiles at 1280x704).
WIDE_TILES_ENV = "UNSLOTH_VIDEO_VAE_WAN_WIDE_TILES"
_STOCK_TILE = (256, 192)  # diffusers AutoencoderKLWan tile_sample_min / tile_sample_stride


def _wide_tiles_enabled() -> bool:
    return os.environ.get(WIDE_TILES_ENV, "").strip().lower() not in ("0", "false", "no", "off")


# (longest tile, edge tile) latents a family's wide tiles keep; Cosmos3: the Wan@16x seam audit floor.
_WIDE_TILE_FLOOR = {"cosmos3-nano": (16, 8), "cosmos3-edge": (16, 8)}


def _wide_axis(
    length: int, n: int, overlap: int, floor: Optional[tuple]
) -> Optional[tuple[int, int]]:
    """(tile, stride) latents for ``n`` tiles over ``length``, or None when ``floor`` rules the count out."""
    if n == 1:
        return length, length
    stride = -(-length // n)
    if floor is None:
        return min(length, stride + overlap), stride
    tile_floor, edge_floor = floor
    if -(-length // stride) != n or length - (n - 1) * stride < edge_floor:
        return None
    return min(length, max(stride + overlap, tile_floor)), stride


def wide_tile_plan(
    family: str,
    latent_shape: tuple,
    ratio: int,
    free: int,
    itemsize: int = 2,
    max_tiles: int = 16,
) -> Optional[tuple[int, int, int, int]]:
    """(min_h, stride_h, min_w, stride_w) sample px, or None. A single-tile axis gets stride >= size: no blend there."""
    coef = _BYTES_PER_LATENT_PIXEL.get(family)
    if coef is None or len(latent_shape) != 5 or ratio <= 0:
        return None
    batch, _, latent_frames, height, width = (int(x) for x in latent_shape)
    spatial, temporal = _OUTPUT_SCALE[family]
    overlap = max(1, (_STOCK_TILE[0] - _STOCK_TILE[1]) // ratio)
    frames = (max(1, latent_frames) - 1) * temporal + 1
    itemsize = max(2, itemsize)
    out_bytes = 2 * max(1, batch) * 3 * frames * height * spatial * width * spatial * itemsize
    best = None
    for n_h in range(1, height + 1):
        for n_w in range(1, width + 1):
            if n_h * n_w > max_tiles or (n_h == 1 and n_w == 1):
                continue
            axis_h = _wide_axis(height, n_h, overlap, _WIDE_TILE_FLOOR.get(family))
            axis_w = _wide_axis(width, n_w, overlap, _WIDE_TILE_FLOOR.get(family))
            if axis_h is None or axis_w is None:
                continue
            (tile_h, stride_h), (tile_w, stride_w) = axis_h, axis_w
            need = coef * itemsize / 2 * max(1, batch) * tile_h * tile_w + out_bytes
            if need * _MARGIN + _MARGIN_BYTES > free:
                continue
            area = (n_h * tile_h) * (n_w * tile_w)
            key = (n_h * n_w, area)
            if best is None or key < best[0]:
                best = (
                    key,
                    (
                        tile_h,
                        stride_h if n_h > 1 else height,
                        tile_w,
                        stride_w if n_w > 1 else width,
                    ),
                )
    if best is None:
        return None
    tile_h, stride_h, tile_w, stride_w = best[1]
    stock_tiles = len(range(0, height, _STOCK_TILE[1] // ratio)) * len(
        range(0, width, _STOCK_TILE[1] // ratio)
    )
    if best[0][0] >= stock_tiles:
        return None
    return tile_h * ratio, stride_h * ratio, tile_w * ratio, stride_w * ratio


# A decoder whose weights are stored narrower than they run (layerwise-cast hooks: LTX-2.5 low-RAM stores bf16 and
# runs float32) is priced at the compute dtype. "0": the stored weight size, as before.
COMPUTE_ITEMSIZE_ENV = "UNSLOTH_VIDEO_VAE_COMPUTE_ITEMSIZE"


def _decoder_itemsize(vae: Any) -> int:
    """Decoder activation element size: the first float weight's, or a cast hook's compute dtype when wider; 4 if unreadable."""
    try:
        size = None
        for param in vae.decoder.parameters():
            if param.is_floating_point():
                size = int(param.element_size())
                break
        if size is None:
            return 4
        if os.environ.get(COMPUTE_ITEMSIZE_ENV, "").strip().lower() in ("0", "false", "no", "off"):
            return size
        from .diffusion_vae_fused import cast_hook_dtypes  # noqa: PLC0415

        for module in vae.decoder.modules():
            dtypes = cast_hook_dtypes(module)
            if dtypes is not None:
                return max(size, int(dtypes[1].itemsize))
        return size
    except Exception:  # noqa: BLE001
        pass
    return 4


def _free_bytes(device: Any) -> Optional[int]:
    """Free device memory + torch's reusable cache (not graph pools) minus the VRAM Budget reserve; CPU: cgroup-capped MemAvailable."""
    if getattr(device, "type", device) == "cpu":
        try:
            from .diffusion_memory import _available_system_memory_mib
            mib = _available_system_memory_mib()
        except Exception:  # noqa: BLE001
            return None
        return None if mib is None else max(0, int(mib)) * 2**20
    try:
        import torch

        from .diffusion_memory import cuda_reusable_cache_bytes, user_budget_reserve_bytes

        free, total = torch.cuda.mem_get_info(device)
        cached = cuda_reusable_cache_bytes(device)
        return max(0, int(free) + cached - user_budget_reserve_bytes(device, total))
    except Exception:  # noqa: BLE001
        return None


# torch's CPU allocator refusals: ``not enough memory`` (Windows commit limit), ``can't allocate memory`` (POSIX ENOMEM).
_CPU_ALLOC_REFUSALS = ("not enough memory", "can't allocate memory")


def _is_oom(exc: BaseException) -> bool:
    from .diffusion_batched import is_oom_error

    if is_oom_error(exc):
        return True
    seen = set()
    cur: Optional[BaseException] = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        msg = str(cur).lower()
        if any(s in msg for s in _CPU_ALLOC_REFUSALS):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


def _in_chain(fn: Any, target: Any) -> bool:
    for _ in range(16):
        if fn is None:
            return False
        if fn is target:
            return True
        from .decode_layers import next_layer  # noqa: PLC0415

        fn = next_layer(fn)
    return False


# Under model CPU offload the denoiser is still on the card until the VAE's hook runs inside decode. "0" = old behaviour.
FREE_AFTER_OFFLOAD_ENV = "UNSLOTH_VIDEO_VAE_FREE_AFTER_OFFLOAD"


def _free_after_offload_enabled() -> bool:
    return os.environ.get(FREE_AFTER_OFFLOAD_ENV, "").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _on_device(module: Any) -> bool:
    try:
        first = next(iter(module.parameters()), None)
    except Exception:  # noqa: BLE001
        return False
    return first is not None and first.device.type != "cpu"


def run_offload_hook_first(vae: Any, logger: Any = None) -> bool:
    """Run the VAE's offload pre-hook before the fit check so it sees the decode's free memory (the decode's own hook
    call then moves nothing). True when the hook ran."""
    if not _free_after_offload_enabled():
        return False
    hook = getattr(vae, "_hf_hook", None)
    if hook is None or "CpuOffload" not in type(hook).__name__:
        return False
    pre_forward = getattr(hook, "pre_forward", None)
    if not callable(pre_forward):
        return False
    prev_model = getattr(getattr(hook, "prev_module_hook", None), "model", None)
    if not (prev_model is not None and _on_device(prev_model)) and _on_device(vae):
        return False
    try:
        pre_forward(vae)
    except Exception as exc:  # noqa: BLE001 - the decode's own hook call still moves them
        if logger is not None:
            logger.debug("video.vae_untiled: offload hook before the fit check failed (%s)", exc)
        return False
    return True


def _decode_device(vae: Any, z: Any) -> Any:
    """Where the decode allocates: the latent's card, unless a multi-GPU split put the VAE on another CUDA card (its
    boundary moves the latent there inside this wrapper). An offloaded VAE (weights on the host) keeps the latent's."""
    device = getattr(z, "device", None)
    try:
        vae_device = next(vae.parameters()).device
    except Exception:  # noqa: BLE001
        return device
    if (
        getattr(vae_device, "type", None) == "cuda"
        and getattr(device, "type", None) == "cuda"
        and vae_device != device
    ):
        return vae_device
    return device


def install_untiled_decode(
    pipe: Any,
    family: str,
    *,
    logger: Any = None,
) -> bool:
    """Wrap ``pipe.vae.decode`` to decode untiled when it fits; the caller gates on placement and speed tier."""
    vae = getattr(pipe, "vae", None)
    decode = getattr(vae, "decode", None)
    if not _enabled() or vae is None or not callable(decode):
        return False
    if (
        family not in _BYTES_PER_LATENT_PIXEL and family not in _BYTES_PER_FRAME_LATENT_PIXEL
    ) or not getattr(vae, "use_tiling", False):
        return False
    if getattr(decode, "_unsloth_untiled_decode", False):
        return True
    stats = {"untiled": 0, "tiled": 0, "wide": 0, "oom_fallback": 0, "paired": 0}
    # Smallest estimates that OOMed, never retried (untiled / wide / two frames per call).
    oom_need: list = []
    oom_wide: list = []
    oom_pair: list = []
    pair_ready = _install_pair_layer(vae)

    def gated(z: Any, *args: Any, **kwargs: Any) -> Any:
        if not getattr(vae, "use_tiling", False):
            return decode(z, *args, **kwargs)
        need = untiled_decode_bytes(
            family, tuple(getattr(z, "shape", ())), itemsize = _decoder_itemsize(vae)
        )
        free = _free_bytes(_decode_device(vae, z))
        fits = (
            need is not None
            and free is not None
            and need * _MARGIN + _MARGIN_BYTES <= free
            and not (oom_need and need >= oom_need[0])
        )
        shape = tuple(getattr(z, "shape", ()))
        extra = (
            pair_frames_extra_bytes(family, shape, itemsize = _decoder_itemsize(vae))
            if fits
            and pair_ready
            and len(shape) == 5
            and shape[2] >= 3
            and _pair_frames_enabled(_decode_device(vae, z))
            else None
        )
        pair = (
            extra is not None
            and (need + extra) * _MARGIN + _MARGIN_BYTES <= free
            and not (oom_pair and need >= oom_pair[0])
        )
        if logger is not None:
            logger.info(
                "video.vae_untiled: decode %s (untiled needs ~%s MiB with margin, %s MiB free)",
                ("untiled, 2 latent frames per call" if pair else "untiled") if fits else "tiled",
                "?"
                if need is None
                else int(((need + (extra if pair else 0)) * _MARGIN + _MARGIN_BYTES) / 2**20),
                "?" if free is None else int(free / 2**20),
            )
        if not fits:
            stats["tiled"] += 1
            wide = None
            ratio = int(getattr(vae, "spatial_compression_ratio", 0) or 0)
            if (
                _wide_tiles_enabled()
                and free is not None
                and hasattr(vae, "tile_sample_min_height")
            ):
                wide = wide_tile_plan(
                    family,
                    tuple(getattr(z, "shape", ())),
                    ratio,
                    free,
                    itemsize = _decoder_itemsize(vae),
                )
            if wide is None or (oom_wide and need is not None and need >= oom_wide[0]):
                return decode(z, *args, **kwargs)
            stock = (
                vae.tile_sample_min_height,
                vae.tile_sample_stride_height,
                vae.tile_sample_min_width,
                vae.tile_sample_stride_width,
            )
            (
                vae.tile_sample_min_height,
                vae.tile_sample_stride_height,
                vae.tile_sample_min_width,
                vae.tile_sample_stride_width,
            ) = wide
            if logger is not None:
                logger.info(
                    "video.vae_untiled: wide tiles %dx%d (stride %dx%d) instead of %dx%d",
                    wide[0],
                    wide[2],
                    wide[1],
                    wide[3],
                    stock[0],
                    stock[2],
                )
            import torch

            try:
                out = decode(z, *args, **kwargs)
                stats["wide"] += 1
                return out
            except Exception as exc:  # noqa: BLE001
                if not _is_oom(exc):
                    raise
            finally:
                (
                    vae.tile_sample_min_height,
                    vae.tile_sample_stride_height,
                    vae.tile_sample_min_width,
                    vae.tile_sample_stride_width,
                ) = stock
            stats["oom_fallback"] += 1
            oom_wide[:] = [min([need, *oom_wide])] if need is not None else oom_wide
            from .diffusion_vae_oom import clear_partial_decode  # noqa: PLC0415

            clear_partial_decode(vae, z)
            torch.cuda.empty_cache()
            if logger is not None:
                logger.warning(
                    "video.vae_untiled: wide tiles ran out of memory; decoding at the stock tile size"
                )
            return decode(z, *args, **kwargs)
        import torch

        if pair:
            out = _paired(z, args, kwargs)
            if out is not _OOM:
                return out
            # pair OOM: never again at this size; retry one frame per call
            oom_pair[:] = [min([need, *oom_pair])]
            from .diffusion_vae_oom import clear_partial_decode  # noqa: PLC0415

            clear_partial_decode(vae, z)
            torch.cuda.empty_cache()
            if logger is not None:
                logger.warning(
                    "video.vae_untiled: 2 latent frames per call ran out of memory; one frame per call"
                )
        vae.use_tiling = False
        try:
            out = decode(z, *args, **kwargs)
            stats["untiled"] += 1
            return out
        except Exception as exc:  # noqa: BLE001
            if not _is_oom(exc):
                raise
        finally:
            vae.use_tiling = True
        # Retried outside the handler so the failed attempt's tensors (held by the traceback) are gone first.
        stats["oom_fallback"] += 1
        oom_need[:] = [min([need, *oom_need])]
        from .diffusion_vae_oom import clear_partial_decode  # noqa: PLC0415

        clear_partial_decode(
            vae, z
        )  # the untiled attempt's causal state goes before the tiled decode
        torch.cuda.empty_cache()
        if logger is not None:
            logger.warning("video.vae_untiled: untiled decode ran out of memory; decoding tiled")
        return decode(z, *args, **kwargs)

    def _paired(z: Any, args: tuple, kwargs: dict) -> Any:
        vae.use_tiling = False
        vae.__dict__[_PAIR_ATTR] = True
        try:
            out = decode(z, *args, **kwargs)
            stats["untiled"] += 1
            stats["paired"] += 1
            return out
        except Exception as exc:  # noqa: BLE001
            if not _is_oom(exc):
                raise
        finally:
            vae.__dict__[_PAIR_ATTR] = False
            vae.use_tiling = True
        return _OOM

    def untiled_when_fits(*args: Any, **kwargs: Any) -> Any:
        try:
            run_offload_hook_first(vae, logger)
            return gated(*args, **kwargs)
        finally:
            # A failed VAE compile restores its eager decode into this slot; the guarded inner call already runs eager.
            # (a layer installed over this one, e.g. the OOM retry's decode scope, keeps it in its __wrapped__ chain)
            if not _in_chain(vae.__dict__.get("decode"), untiled_when_fits):
                vae.decode = untiled_when_fits

    untiled_when_fits._unsloth_untiled_decode = True
    untiled_when_fits._unsloth_untiled_stats = stats
    vae._unsloth_untiled_stats = stats
    vae.decode = untiled_when_fits
    if logger is not None:
        logger.info("video.vae_untiled: resident %s VAE decodes untiled when it fits", family)
    return True


def untiled_decode_stats(pipe: Any) -> Optional[dict]:
    """Copy of decode-route counts since load (``wide`` is a subset of ``tiled``); None if not installed."""
    stats = getattr(getattr(pipe, "vae", None), "_unsloth_untiled_stats", None)
    return dict(stats) if isinstance(stats, dict) else None


def decode_stats_delta(before: Optional[dict], after: Optional[dict]) -> Optional[dict]:
    """Per-render counts from two ``untiled_decode_stats`` reads."""
    if after is None:
        return None
    before = before or {}
    return {k: v - before.get(k, 0) for k, v in after.items()}
