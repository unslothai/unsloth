# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Torch-free; filter rows per request by id, never in place."""

from __future__ import annotations

from typing import List, Literal, Optional

from models.inference import VideoLimits
from utils.lazy_model import BaseModel

from .diffusion_families import prequant_only_repo_ids
from .diffusion_families import _FAMILIES as IMAGE_FAMILIES
from .diffusion_families import (
    detect_family,
    family_sd_cpp_supported,
    family_selectable,
    mirror_repo,
    pipeline_device_refused,
)
from .diffusion_inference_info import family_inference_infos
from .torch_free import torch_absent
from .video_families import _FAMILIES as VIDEO_FAMILIES
from .video_families import pipeline_available_video_families, video_family_limits


class MediaCatalogModel(BaseModel):
    id: str
    kind: Literal["image", "video"]
    family: str
    display_name: str
    # Decimal bytes of the bf16 weights resident at once.
    size_bytes: Optional[int] = None
    low_vram: bool = False
    # What a clip may ask for; null on image rows.
    video_limits: Optional[VideoLimits] = None


class MediaCatalogResponse(BaseModel):
    models: List[MediaCatalogModel] = []


def _gb_to_bytes(gb: Optional[float]) -> Optional[int]:
    return None if gb is None else round(gb * 1e9)


def _row(
    kind: str,
    fam,
    repo: str,
    size_gb: Optional[float],
    low_vram: bool = False,
):
    # Prefer the unsloth mirror: gated vendor repos stay out. One that only stores FP8 or INT8 files is no model to load.
    repo_id = mirror_repo(repo) or repo
    if repo_id.lower() in prequant_only_repo_ids() and not repo_id.endswith("-GGUF"):
        repo_id = repo
    return MediaCatalogModel(
        id = repo_id,
        kind = kind,
        family = fam.name,
        display_name = repo_id.rsplit("/", 1)[-1],
        size_bytes = _gb_to_bytes(size_gb),
        low_vram = low_vram,
        video_limits = video_family_limits(fam) if kind == "video" else None,
    )


# The Images page's GGUF rows, in its order, and the layered model, which the catalog lists with PyTorch too.
_IMAGE_GGUFS = (
    "unsloth/Z-Image-Turbo-GGUF",
    "unsloth/Z-Image-GGUF",
    "unsloth/MiniMax-H3-Image-GGUF",
    "unsloth/flux-3-image-klein-GGUF",
    "unsloth/flux-3-image-klein-base-GGUF",
    "unsloth/MOSS-Image-SFT-GGUF",
    "unsloth/MOSS-Image-Base-GGUF",
    "unsloth/Qwen-Image-2.1-GGUF",
    "unsloth/Qwen-Image-2.1-Turbo-GGUF",
    "unsloth/Qwen-Image-2512-GGUF",
    "unsloth/Qwen-Image-GGUF",
    "unsloth/FLUX.1-schnell-GGUF",
    "unsloth/FLUX.1-dev-GGUF",
    "QuantStack/FLUX.1-Krea-dev-GGUF",
    "unsloth/FLUX.2-klein-4B-GGUF",
    "unsloth/FLUX.2-klein-9B-GGUF",
    "unsloth/Qwen-Image-Edit-2511-GGUF",
    "unsloth/FLUX.1-Kontext-dev-GGUF",
    "unsloth/Qwen-Image-Layered-GGUF",
)


def _rows_without_torch() -> List[MediaCatalogModel]:
    """Only what the native engine draws: a pipeline needs PyTorch and its load is refused. Diffusers is not needed."""
    from .video_sd_cpp import native_family_names

    rows = []
    for repo in _IMAGE_GGUFS:
        fam = detect_family(repo)
        if fam is not None and family_sd_cpp_supported(fam):
            rows.append(_row("image", fam, repo, None, low_vram = True))
    native = (*native_family_names(), "minimax-h3")
    for fam in VIDEO_FAMILIES:
        if fam.gguf_repo and fam.name in native:
            rows.append(_row("video", fam, fam.gguf_repo, None, low_vram = True))
    return rows


def media_catalog_payload(device: Optional[str] = None) -> MediaCatalogResponse:
    if torch_absent():
        return MediaCatalogResponse(models = _rows_without_torch())
    bf16_gb = {
        info["family"]: info["estimated_resident_gb"].get("bf16")
        for info in family_inference_infos()
    }
    rows = []
    for fam in IMAGE_FAMILIES:
        if family_selectable(fam) and not pipeline_device_refused(fam, device):
            rows.append(_row("image", fam, fam.base_repo, bf16_gb.get(fam.name)))
        if fam.catalog_gguf_repo:
            rows.append(_row("image", fam, fam.catalog_gguf_repo, None, low_vram = True))
    # A refused pipeline drops only its row: the GGUF still loads natively.
    runnable = {fam.name for fam in pipeline_available_video_families(device = device)}
    for fam in VIDEO_FAMILIES:
        if not family_selectable(fam):
            continue
        if fam.name in runnable:
            sizes = fam.bf16_components_gb
            rows.append(_row("video", fam, fam.base_repo, sum(sizes) if sizes else None))
        if fam.gguf_repo:
            rows.append(_row("video", fam, fam.gguf_repo, None, low_vram = True))
    return MediaCatalogResponse(models = rows)
