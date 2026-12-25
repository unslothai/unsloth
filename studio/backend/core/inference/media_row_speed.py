# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Which GGUF and bitsandbytes rows of the Images and Video model lists are slow on this card, for ``/api/system``.
Slow = a picture or clip takes at least 1.5 times as long as with the model's fastest row. A row that is not named
here keeps the list's own rule: a GGUF beside a 16-bit row is slow, anything else is not."""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

# Asked about the 4-bit file, which the list recommends. Timings: #26351.
IMAGE_GGUF_ROWS = (
    "unsloth/flux-3-image-klein-GGUF",
    "unsloth/flux-3-image-klein-base-GGUF",
    "unsloth/Qwen-Image-2.1-GGUF",
    "unsloth/Qwen-Image-2.1-Turbo-GGUF",
    "unsloth/Qwen-Image-2512-GGUF",
    "unsloth/Qwen-Image-Edit-2511-GGUF",
    "unsloth/Z-Image-Turbo-GGUF",
)
VIDEO_GGUF_ROWS = ("unsloth/LTX-2.5-GGUF", "unsloth/LTX-2.3-GGUF")
# Ryzen AI Max runs these as stored and still takes at most 1.2 times as long.
RYZEN_AI_MAX_FAMILIES = frozenset(
    {"flux.3-klein", "flux.3-klein-base", "qwen-image-2.1", "z-image"}
)
# Timed on NVIDIA only.
SLOW_BNB_ROWS = {"unsloth/Z-Image-Turbo-unsloth-bnb-4bit": "unsloth/Z-Image-Turbo-GGUF"}

# Off in any of these stops the compiled unpacking or the INT8 multiply. Names only: their modules import Triton.
_COMPILE_DEQUANT = "UNSLOTH_DIFFUSION_GGUF_COMPILE_DEQUANT"
SWITCHES = {
    "cuda": (
        _COMPILE_DEQUANT,
        "UNSLOTH_DIFFUSION_INT8_GEMM",
        "UNSLOTH_DIFFUSION_INT8_ROTQUANT",
        "UNSLOTH_NATIVE_INT8_ROTQ",
        "UNSLOTH_NATIVE_INT8_EAGER",
        "UNSLOTH_NATIVE_INT8_GEMM",
    ),
    "rocm": (_COMPILE_DEQUANT, "UNSLOTH_DIFFUSION_ROCM_COMPILE", "UNSLOTH_NATIVE_INT8_RDNA_TRITON"),
}


@lru_cache(maxsize = None)
def _family(repo: str, video: bool) -> Any:
    if video:
        from .video_families import detect_video_family
        return detect_video_family(repo)
    from .diffusion_families import detect_family
    return detect_family(repo)


def _image_gguf_keeps_up(repo: str, target: Any) -> bool:
    import torch

    from . import diffusion_gguf_int8, diffusion_gguf_w8a8

    fam = _family(repo, False)
    if getattr(target, "backend", None) == "rocm":
        from .rocm_bf16 import _device_gfx_arch
        return (
            getattr(fam, "name", None) in RYZEN_AI_MAX_FAMILIES
            and getattr(target, "dtype", None) == torch.bfloat16
            and _device_gfx_arch(torch, diffusion_gguf_w8a8._card_index(target)) == "gfx1151"
        )
    return (
        diffusion_gguf_int8.takes(fam, target, f"{repo}-Q4_K_M.gguf", repo)
        and diffusion_gguf_w8a8._refusal(fam, target, None, patched = True) is None
    )


def _video_gguf_keeps_up(repo: str, target: Any) -> bool:
    from . import diffusion_gguf_w8a8
    fam = _family(repo, True)
    return (
        getattr(fam, "name", None) in diffusion_gguf_w8a8.FAMILIES
        and diffusion_gguf_w8a8._refusal(fam, target, None, patched = True) is None
    )


def _kernels_off(target: Any) -> bool:
    from .diffusion_speed import torch_compile_runtime_available

    # Without a compiler (Windows with no Visual Studio headers) the unpacking stays uncompiled.
    if not torch_compile_runtime_available():
        return True
    switches = SWITCHES.get(getattr(target, "backend", None), ())
    return any(
        (os.environ.get(name) or "").strip().lower() in ("0", "off", "false", "no")
        for name in switches
    )


def slow_media_rows(target: Any) -> dict[str, bool]:
    """Lowercased repo id -> whether the row is slow on ``target``, only where that differs from the list's own rule."""
    if _kernels_off(target):
        return {}
    rows = {repo: False for repo in IMAGE_GGUF_ROWS if _image_gguf_keeps_up(repo, target)}
    if getattr(target, "backend", None) != "rocm":
        rows.update({bnb: True for bnb, gguf in SLOW_BNB_ROWS.items() if gguf in rows})
    rows.update({repo: False for repo in VIDEO_GGUF_ROWS if _video_gguf_keeps_up(repo, target)})
    return {repo.lower(): slow for repo, slow in rows.items()}
