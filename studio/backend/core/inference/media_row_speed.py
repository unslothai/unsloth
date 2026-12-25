# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Which GGUF and bitsandbytes rows of the Images and Video model lists are slow on this card, for ``/api/system``.
Slow = a picture or clip takes at least 1.5 times as long as with the model's fastest row. A row that is not named
here keeps the list's own rule: a GGUF beside a 16-bit row is slow, anything else is not."""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

# Asked about the 4-bit file, which the list recommends. Seconds with the GGUF against the INT8 file of the same model:
# RTX 3090 FLUX.3 klein 6.2 / 4.5, its base 32.9 / 22.4, Z-Image-Turbo 4.4 / 3.2, Qwen-Image-2.1 15.0 / 10.0, Turbo 5.1 / 3.5.
IMAGE_GGUF_ROWS = (
    "unsloth/flux-3-image-klein-GGUF",
    "unsloth/flux-3-image-klein-base-GGUF",
    "unsloth/Qwen-Image-2.1-GGUF",
    "unsloth/Qwen-Image-2.1-Turbo-GGUF",
    "unsloth/Qwen-Image-2512-GGUF",
    "unsloth/Qwen-Image-Edit-2511-GGUF",
    "unsloth/Z-Image-Turbo-GGUF",
)
# LTX-2.5: RTX 5090 18.5 / 17.5 s, Ryzen AI Max 144 / 141 to 145 s.
VIDEO_GGUF_ROWS = ("unsloth/LTX-2.5-GGUF", "unsloth/LTX-2.3-GGUF")
# Ryzen AI Max runs these as stored and is still close: klein 25.6 / 23.3 s, Z-Image-Turbo 20.5 / 18.2,
# Qwen-Image-2.1 73.2 / 60.8, Turbo 25.8 / 21.8.
RYZEN_AI_MAX_FAMILIES = frozenset(
    {"flux.3-klein", "flux.3-klein-base", "qwen-image-2.1", "z-image"}
)
# NVIDIA only: RTX 3090 9.1 to 10.0 s against 4.4 with the GGUF and 3.2 with the INT8 file.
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


def _switched_off(target: Any) -> bool:
    switches = SWITCHES.get(getattr(target, "backend", None), ())
    return any(
        (os.environ.get(name) or "").strip().lower() in ("0", "off", "false", "no")
        for name in switches
    )


def slow_media_rows(target: Any) -> dict[str, bool]:
    """Lowercased repo id -> whether the row is slow on ``target``, only where that differs from the list's own rule."""
    if _switched_off(target):
        return {}
    rows = {repo: False for repo in IMAGE_GGUF_ROWS if _image_gguf_keeps_up(repo, target)}
    if getattr(target, "backend", None) != "rocm":
        rows.update({bnb: True for bnb, gguf in SLOW_BNB_ROWS.items() if gguf in rows})
    rows.update({repo: False for repo in VIDEO_GGUF_ROWS if _video_gguf_keeps_up(repo, target)})
    return {repo.lower(): slow for repo, slow in rows.items()}
