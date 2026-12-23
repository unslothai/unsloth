# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MiniMax-H3 (video) int8 on ROCm RDNA: the hosted INT8-ConvRot denoiser read as native W8A8 Linears on the RDNA
Triton kernels, the same reader and kernels MiniMax-H3-Image uses (``diffusion_minimax_h3_image_rdna``).

CUDA seeds that file as torchao tensors. On ROCm the dense torchao quant is refused (an NVIDIA tensor-core path) and
Windows ROCm has only Studio's torchao stub, so an explicit int8 H3 video load was refused there. The hosted
``MiniMax-H3-INT8-ConvRot.safetensors`` (and its Ref2VA twin) stores per-row int8 codes and row scales in the g256
ConvRot basis, so it is read here with plain ``safetensors``: every quantised Linear (the 50 blocks, the token refiner
and the context embedder, as the torchao build quantises them) becomes a ``NativeWeightOnlyLinear`` over the stored
codes, nothing quantised at load; the curve-form AdaLN is installed by ``h3_prepare_prequant_model``.

Explicit ``transformer_quant="int8"``, and Auto (an unset precision) on the same cards (``UNSLOTH_H3_VIDEO_RDNA_AUTO=0``
opts Auto out); gfx1151 (``ROCM_IMAGE_HOSTED_INT8_ARCHS``) and gfx1201 (``H3_VIDEO_RDNA_EXTRA_ARCHS``), bf16
only. Kill switches: ``UNSLOTH_H3_VIDEO_RDNA_W8A8=0`` (this route), ``UNSLOTH_H3_VIDEO_RDNA_GFX1201=0`` (gfx1151 only)
and the shared ones (``UNSLOTH_NATIVE_INT8_ACT=0``,
``UNSLOTH_NATIVE_INT8_RDNA_TRITON=0``, ``UNSLOTH_ROCM_IMAGE_HOSTED_INT8=0``, ``UNSLOTH_DIFFUSION_INT8_CONVROT=0``).
Torch-free at import."""

from __future__ import annotations

import os
import time
from typing import Any, Optional

H3_VIDEO_RDNA_ENV = "UNSLOTH_H3_VIDEO_RDNA_W8A8"
H3_VIDEO_FAMILY = "minimax-h3"
RDNA_H3_VIDEO_W8A8_REASON = "int8 W8A8 on the RDNA Triton kernels, read from the hosted INT8-ConvRot denoiser (measured on gfx1151)"
H3_VIDEO_RDNA_AUTO_ENV = "UNSLOTH_H3_VIDEO_RDNA_AUTO"
H3_VIDEO_RDNA_GFX1201_ENV = "UNSLOTH_H3_VIDEO_RDNA_GFX1201"
# gfx1201 (R9700 32 GB): the same denoiser Linears as MiniMax-H3-Image (66.3 GB bf16, 20.3 GB int8), whose RDNA route
# runs 1.40 s/step there vs 2.93 on torchao's per-Linear torch._int_mm (2048x2048, the same hosted ConvRot codes). Off
# this route Linux Auto runs the video denoiser on that torchao path, and Windows (torchao stub) loads it bf16.
H3_VIDEO_RDNA_EXTRA_ARCHS = frozenset({"gfx1201"})
RDNA_H3_VIDEO_AUTO_REASON = (
    "auto: int8 W8A8 on the RDNA Triton kernels (2.0-2.3x faster than GGUF Q8_0 on gfx1151)"
)
# Auto takes the route by default: on gfx1151 at 864x480x124, 20 steps, a clip takes 856 s (Linux) / 884 s (Windows)
# on this route vs 1961 / 1747 s on GGUF Q8_0. UNSLOTH_H3_VIDEO_RDNA_AUTO=0 opts out.
RDNA_H3_VIDEO_AUTO_MEASURED = True
_OFF = ("0", "off", "false", "no")
_ON = ("1", "on", "true", "yes")


def rdna_h3_video_enabled() -> bool:
    return (os.environ.get(H3_VIDEO_RDNA_ENV) or "").strip().lower() not in _OFF


def rdna_h3_video_auto_enabled() -> bool:
    raw = (os.environ.get(H3_VIDEO_RDNA_AUTO_ENV) or "").strip().lower()
    if raw in _OFF:
        return False
    if raw in _ON:
        return True
    return RDNA_H3_VIDEO_AUTO_MEASURED


def h3_video_rdna_archs() -> frozenset:
    """The gfx archs whose cards may read the hosted H3 video denoiser on the RDNA kernels."""
    from .diffusion_rocm_hosted_int8 import ROCM_IMAGE_HOSTED_INT8_ARCHS

    if (os.environ.get(H3_VIDEO_RDNA_GFX1201_ENV) or "").strip().lower() in _OFF:
        return ROCM_IMAGE_HOSTED_INT8_ARCHS
    return ROCM_IMAGE_HOSTED_INT8_ARCHS | H3_VIDEO_RDNA_EXTRA_ARCHS


def rdna_h3_video_auto_reason(
    fam: Any,
    target: Any,
    *,
    dtype: Any = None,
    probe: bool = False,
) -> Optional[str]:
    """Auto's int8 pick for an unset MiniMax-H3 denoiser precision on a ROCm RDNA card the route applies to, else None
    (Auto's other rules stand). ``probe=False``: planning, before eviction (the load probes). Never raises."""
    if not rdna_h3_video_auto_enabled():
        return None
    if rdna_h3_video_w8a8_reason(fam, target, "int8", dtype = dtype, probe = probe) is None:
        return None
    return RDNA_H3_VIDEO_AUTO_REASON


def _target_device(target: Any) -> Optional[str]:
    if getattr(target, "device", None) != "cuda":
        return None
    ordinal = getattr(target, "ordinal", None)
    return "cuda" if ordinal is None else f"cuda:{int(ordinal)}"


def rdna_h3_video_w8a8_reason(
    fam: Any,
    target: Any,
    requested: Optional[str],
    *,
    dtype: Any = None,
    probe: bool = True,
) -> Optional[str]:
    """Why an explicit int8 MiniMax-H3 video load on ``target`` reads the hosted INT8-ConvRot denoiser as native W8A8
    Linears on the RDNA Triton kernels, else None: an explicit int8 request, a ROCm card of a measured arch, bf16
    compute, every kill switch on, and (``probe``) the kernels' parity probe passed on that card. ``probe=False``
    (preflight, before eviction) skips the probe; the load probes again. Never raises."""
    try:
        if getattr(fam, "name", None) != H3_VIDEO_FAMILY or not rdna_h3_video_enabled():
            return None
        from .diffusion_transformer_quant import TQ_INT8, normalize_transformer_quant

        if normalize_transformer_quant(requested) != TQ_INT8:
            return None
        from .diffusion_minimax_h3_image_rdna import rdna_card_ready, rdna_shared_switched_off

        if rdna_shared_switched_off():
            return None
        device = _target_device(target)
        if device is None:
            return None
        if dtype is None:
            dtype = getattr(target, "dtype", None)
        if not rdna_card_ready(device, dtype, probe = probe, archs = h3_video_rdna_archs()):
            return None
        return RDNA_H3_VIDEO_W8A8_REASON
    except Exception:  # noqa: BLE001 - unanswerable keeps today's answer
        return None


def load_h3_video_rdna_transformer(
    transformer_cls: Any,
    base: str,
    source: Any,
    *,
    config_source: str,
    subfolder: str,
    device: Any,
    hf_token: Optional[str],
    cache_dir: Optional[str],
    local_files_only: bool,
    logger: Any = None,
) -> Optional[Any]:
    """The MiniMax-H3 denoiser ``subfolder`` from ``source``'s hosted INT8-ConvRot safetensors, every quantised Linear
    native W8A8 on ``device``, or None (the caller keeps its released bf16 denoiser). ``config_source``: where the
    transformer config is read (the staged base). Raises only an allocation failure."""
    try:
        from accelerate import init_empty_weights

        from .diffusion_convrot import DEFAULT_CONVROT_GROUPSIZE
        from .diffusion_minimax_h3_image_rdna import _metadata_refusal, read_hosted_rdna_linears
        from .diffusion_native_hosted import hosted_metadata
        from .diffusion_prequant import (
            _load_transformer_config,
            _resolve_checkpoint_path,
            native_convrot_read,
        )
        from .diffusion_rocm_hosted_int8 import _is_convrot_safetensors, rocm_convrot_source
        from .diffusion_transformer_quant import TQ_INT8
        from .video_minimax_h3_adaln import h3_prepare_prequant_model

        t0 = time.perf_counter()
        convrot = rocm_convrot_source(source)
        if convrot is None:
            _log(
                logger,
                "info",
                f"{getattr(source, 'location', None)} offers no INT8-ConvRot safetensors build",
            )
            return None
        # Windows ROCm: torchao is Studio's stub, and only this scope lets the resolver hand out a ConvRot file
        with native_convrot_read():
            path = _resolve_checkpoint_path(
                convrot,
                hf_token,
                cache_dir,
                local_files_only = local_files_only,
                scheme = TQ_INT8,
                logger = logger,
            )
        if path is None or not _is_convrot_safetensors(os.path.basename(str(path))):
            _log(logger, "info", "no hosted INT8-ConvRot denoiser reachable")
            return None
        path = str(path)
        group = int(DEFAULT_CONVROT_GROUPSIZE)
        meta = hosted_metadata(path)
        problem = _metadata_refusal(meta, base, group, family = H3_VIDEO_FAMILY)
        if problem:
            _log(logger, "info", f"hosted INT8-ConvRot denoiser not used ({problem})")
            return None
        config = _load_transformer_config(
            transformer_cls,
            config_source,
            hf_token,
            cache_dir,
            path,
            subfolder,
            local_files_only = local_files_only,
        )
        with init_empty_weights(include_buffers = False):
            model = transformer_cls.from_config(config)
        # Hosted H3 denoisers carry a pruned curve-form AdaLN: reshape it, or the strict load fails.
        h3_prepare_prequant_model(logger)(model, meta)
        built = read_hosted_rdna_linears(
            model,
            path,
            meta,
            device = device,
            group = group,
            # The torchao build quantises the text-conditioning Linears too: the same codes run W8A8 here.
            dense_prefixes = (),
            log = lambda level, message: _log(logger, level, message.replace("DiT", "denoiser")),
            logger = logger,
        )
        if built is None:
            return None
        model, native_count, _quantised = built
        _log(
            logger,
            "info",
            f"read the hosted INT8-ConvRot denoiser ({os.path.basename(path)}) as {native_count} native W8A8 "
            f"Linears (RDNA Triton kernels) in {time.perf_counter() - t0:.1f} s",
        )
        return model
    except Exception as exc:  # noqa: BLE001 - an unusable file keeps the caller's load
        from .diffusion_batched import is_host_memory_error
        from .diffusion_native_hosted import raise_if_allocation_failure
        from .video_minimax_h3 import H3_TRANSFORMER_BF16_GB
        from .video_minimax_h3_te import h3_host_memory_error

        if is_host_memory_error(exc):
            raise h3_host_memory_error("denoiser", H3_TRANSFORMER_BF16_GB, exc) from exc
        raise_if_allocation_failure(exc)
        _log(
            logger,
            "warning",
            f"hosted INT8-ConvRot native read failed: {type(exc).__name__}: {str(exc)[:200]}",
        )
        return None


def _log(logger: Any, level: str, message: str) -> None:
    if logger is not None:
        getattr(logger, level)("video.minimax_h3.rdna: %s", message)
