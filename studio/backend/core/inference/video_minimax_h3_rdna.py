# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""H3 video int8 on ROCm RDNA as native W8A8 Linears; torch-free at import."""

from __future__ import annotations

import os
import sys
import time
from typing import Any, Optional

from .diffusion_load_stop import raise_if_load_stopped

H3_VIDEO_RDNA_ENV = "UNSLOTH_H3_VIDEO_RDNA_W8A8"
H3_VIDEO_FAMILY = "minimax-h3"
RDNA_H3_VIDEO_W8A8_REASON = "int8 W8A8 on the RDNA Triton kernels, read from the hosted INT8-ConvRot denoiser (measured on gfx1151, gfx1200 and gfx1201)"
H3_VIDEO_RDNA_AUTO_ENV = "UNSLOTH_H3_VIDEO_RDNA_AUTO"
H3_VIDEO_RDNA_GFX1201_ENV = "UNSLOTH_H3_VIDEO_RDNA_GFX1201"
H3_VIDEO_RDNA_GFX1200_ENV = "UNSLOTH_H3_VIDEO_RDNA_GFX1200"
# Off this route gfx1201 runs torchao's torch._int_mm on Linux and bf16 on Windows.
H3_VIDEO_RDNA_EXTRA_ARCHS = frozenset({"gfx1201"})
# RX 9060 XT: measured on Linux only.
H3_VIDEO_RDNA_LINUX_ARCHS = frozenset({"gfx1200"})
RDNA_H3_VIDEO_AUTO_REASON = (
    "auto: int8 W8A8 on the RDNA Triton kernels (2.0-2.3x faster than GGUF Q8_0 on gfx1151)"
)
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
    from .diffusion_rocm_hosted_int8 import ROCM_IMAGE_HOSTED_INT8_ARCHS

    archs = ROCM_IMAGE_HOSTED_INT8_ARCHS
    if (os.environ.get(H3_VIDEO_RDNA_GFX1201_ENV) or "").strip().lower() not in _OFF:
        archs |= H3_VIDEO_RDNA_EXTRA_ARCHS
    linux = sys.platform.startswith("linux")
    if linux and (os.environ.get(H3_VIDEO_RDNA_GFX1200_ENV) or "").strip().lower() not in _OFF:
        archs |= H3_VIDEO_RDNA_LINUX_ARCHS
    return archs


def rdna_h3_video_auto_reason(
    fam: Any,
    target: Any,
    *,
    dtype: Any = None,
    probe: bool = False,
) -> Optional[str]:
    """Never raises; probe=False is for planning before eviction, and the load probes."""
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
    """probe=False skips the kernel parity probe. Never raises."""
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
    """None means the caller keeps its released bf16 denoiser; raises only an allocation failure."""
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
        # On Windows ROCm torchao is a stub: only this scope lets the resolver return a ConvRot file.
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
            # Empty because the hosted file quantises the text-conditioning Linears too.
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
        raise_if_load_stopped()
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
