# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Host RAM of a 16-bit video checkpoint that a card without bf16 loads in float32, asked before the download."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Optional

# Connectors inside the LTX-2.5 file, which the family table counts with the denoiser and with the other parts.
_LTX25_CONNECTORS_IN_FILE_GB = 4.04
_PACKED_NAME = re.compile(
    r"(?<![a-z0-9])(fp8|fp4|int8|int4|nf4|nvfp4|mxfp8|float8|e4m3(fn)?|e5m2|convrot|w\da8)(?![a-z0-9])",
    re.IGNORECASE,
)
_PLAIN_DTYPES = frozenset({"F64", "F32", "F16", "BF16", "I64", "I32", "BOOL"})
# An 8-bit file with 16-bit parts beside it stays below this share of the bf16 denoiser.
_PACKED_SHARE = 0.8


def _dense_file_gb(fam: Any, repo: Optional[str], filename: Optional[str]) -> float:
    """Float32 GB of a 16-bit checkpoint. 0 for a packed one: it stays packed, and maybe in its file."""
    from .diffusion_comfy_quant import _read_header
    from .video_cpu_host import _checkpoint_size

    if _PACKED_NAME.search(Path(str(filename or "")).name):
        return 0.0
    size, local = _checkpoint_size(repo, filename)
    if local is not None:
        header, _base = _read_header(local)
        width = {"F64": 0.5, "F32": 1.0, "F16": 2.0, "BF16": 2.0}
        total = 0.0
        for key, entry in header.items():
            if key == "__metadata__":
                continue
            if entry["dtype"] not in _PLAIN_DTYPES or key.endswith(".comfy_quant"):
                return 0.0
            first, last = entry["data_offsets"]
            total += (last - first) * width.get(entry["dtype"], 1.0)
        return total / 1e9
    denoiser = float(fam.bf16_components_gb[0])
    if not size:
        return denoiser * 2.0
    return size * 2.0 / 1e9 if size / 1e9 >= denoiser * _PACKED_SHARE else 0.0


def _float32_need(
    fam: Any,
    target: Any,
    *,
    model_kind: str,
    checkpoint_repo: Optional[str],
    checkpoint_filename: Optional[str],
    base: Optional[str],
    text_encoder_quant: Optional[str],
    speed_mode: Optional[str],
) -> Optional[tuple[float, float]]:
    """(GB in all, GB of the text encoder) that the load holds in RAM, without its working memory."""
    from . import video
    from .diffusion_precision import normalize_te_quant

    denoiser, encoder, other = (float(gb) for gb in fam.bf16_components_gb)
    if model_kind == "single_file":
        dense = _dense_file_gb(fam, checkpoint_repo, checkpoint_filename)
    elif video._te_base_is_official(fam, str(base)):
        dense = denoiser * 2.0
    else:
        return None  # another repository may hold a smaller denoiser
    scheme, auto, dropped = video.settle_video_te_quant(
        fam, text_encoder_quant, base = base, speed_mode = speed_mode, target = target
    )
    if fam.name == "ltx-2.5":
        from .video_ltx25 import ltx25_te_host_gb
        other -= _LTX25_CONNECTORS_IN_FILE_GB
        te_gb = ltx25_te_host_gb(scheme, base, bf16_gb = encoder, scale = 2.0)
    else:
        if model_kind == "single_file":
            other = 0.0  # the file holds the decoders and the connectors too
        # The released encoder is stored in float32 and stays in its file.
        te_gb = encoder / 2.0 if normalize_te_quant(scheme) and not (auto and dropped) else 0.0
    return dense + other * 2.0 + te_gb, te_gb


def _instead(fam: Any, target: Any, model_kind: str, total_mib: int) -> str:
    gguf = getattr(fam, "gguf_repo", None)
    options = [f"the GGUF from {gguf}"] if gguf else []
    if fam.name == "ltx-2.5" and model_kind == "single_file":
        from .video_ltx25_lowram import decide_lowram
        route = decide_lowram(fam, target, model_kind = "pipeline", base = fam.base_repo)
        if route.engaged:
            options.insert(0, f"{fam.base_repo} (about {route.need_mib / 1024:.0f} GB)")
    return f"Load {' or '.join(options)} instead, use" if options else "Use"


def fp16_video_host_shortfall(
    fam: Any,
    target: Any,
    *,
    model_kind: str,
    checkpoint_repo: Optional[str] = None,
    checkpoint_filename: Optional[str] = None,
    base: Optional[str] = None,
    text_encoder_quant: Optional[str] = None,
    speed_mode: Optional[str] = None,
) -> Optional[str]:
    """MiniMax-H3 and the LTX-2.5 repository have checks of their own. Whatever cannot be sized is not refused."""
    try:
        import torch

        from .diffusion_fp16_guard import fp16_promotes_to_fp32
        from .diffusion_small_host import (
            HOST_RAM_CHECK_ENV,
            host_ram_check_disabled,
            host_ram_mib,
            small_host_disabled,
        )

        if (
            getattr(target, "device", None) != "cuda"
            or getattr(target, "dtype", None) is not torch.float16
            or getattr(fam, "modular_workflow", None)
            or not fp16_promotes_to_fp32(fam)
            or model_kind not in ("pipeline", "single_file")
            or (fam.name == "ltx-2.5" and model_kind == "pipeline")
            or host_ram_check_disabled()
            or small_host_disabled()
        ):
            return None
        need = _float32_need(
            fam,
            target,
            model_kind = model_kind,
            checkpoint_repo = checkpoint_repo,
            checkpoint_filename = checkpoint_filename,
            base = base or fam.base_repo,
            text_encoder_quant = text_encoder_quant,
            speed_mode = speed_mode,
        )
        total_mib = host_ram_mib()[0]
        if need is None or not total_mib:
            return None
        need_mib, encoder_mib = (gb * 1e9 / 1048576 for gb in need)
        if need_mib <= total_mib:
            return None
        encoder = f" (text encoder {encoder_mib / 1024:.1f})" if encoder_mib else ""
        return (
            f"Not enough system RAM to load this model: {getattr(fam, 'label', None) or fam.name} on this GPU (no "
            f"native bfloat16) loads in float32, which needs about {need_mib / 1024:.1f} GB of host memory{encoder} "
            f"and {total_mib / 1024:.1f} GB is available. {_instead(fam, target, model_kind, total_mib)} a bfloat16 "
            f"GPU (NVIDIA Ampere or newer), or set {HOST_RAM_CHECK_ENV}=0 to try anyway."
        )
    except Exception:  # noqa: BLE001 -- a probe must never refuse a load it cannot size
        return None
