# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""GGUF image picks PyTorch cannot hold on this Mac: they load on the native engine instead of being refused.

PyTorch keeps the image model, a 16-bit or INT8 text encoder and the VAE in memory together. sd.cpp maps every file, so
its weights stay file pages, and its auto-fit reads what does not fit from the disk. Only a text encoder or VAE may end
up there (one read per picture): a Mac whose GPU cannot keep the image model itself, 8 GB ones included, is refused."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Optional

from core.inference.diffusion_device import resolve_diffusion_device_target
from core.inference.diffusion_families import (
    _MIRROR_UPSTREAM,
    DiffusionFamily,
    canonical_base,
    family_sd_cpp_supported,
    named_variant_base,
    resolve_base_repo,
)

logger = logging.getLogger(__name__)

MAC_NATIVE_WHEN_SHORT_ENV = "UNSLOTH_DIFFUSION_MAC_NATIVE_WHEN_SHORT"

# sd.cpp's auto-fit (src/core/backend_fit.cpp): the image model stays on the GPU when it fits beside these.
_ENGINE_COMPUTE_MIB = 2048
_ENGINE_GPU_MARGIN_MIB = 512

# Hosted INT8 encoder file + VAE at bf16, as the load counts them; the rounded-up family table would move picks that fit.
_HOSTED_COMPANIONS_MIB = {
    "flux.2-dev": 23491,
    "flux.3-klein": 5164,
    "flux.3-klein-base": 5164,
    "krea-2": 5246,
    "qwen-image": 8801,
    "qwen-image-2.1": 9560,
    "qwen-image-edit": 8801,
}
_TABLE_ROUNDING_MIB = 64

# Hub sizes already read, so the plan and the load of one pick answer alike.
_GGUF_BYTES: dict[tuple[str, str], int] = {}


def _hub_bytes(repo_id: str, name: str, hf_token: Optional[str]) -> int:
    from huggingface_hub import HfApi
    from core.inference.hub_reachability import model_info

    # Bounded: a stalled Hub must not hold the load.
    info = model_info(HfApi(), repo_id, files_metadata = True, token = hf_token)
    return next((int(f.size or 0) for f in info.siblings or () if f.rfilename == name), 0)


def _gguf_bytes(repo_id: str, name: str, hf_token: Optional[str], allow_network: bool) -> int:
    from core.inference.gpu_residency import _cached_pick

    key = (str(repo_id), str(name))
    if key in _GGUF_BYTES:
        return _GGUF_BYTES[key]
    path = _cached_pick(repo_id, name)
    size = Path(path).stat().st_size if path is not None else 0
    if not size and allow_network and not Path(repo_id).expanduser().exists():
        size = _hub_bytes(repo_id, name, hf_token)
    if size:
        _GGUF_BYTES[key] = int(size)
    return int(size)


def _outgrows(fam: DiffusionFamily, base: str, gguf_bytes: int, target: Any) -> bool:
    """Whether the load's own weight check refuses this pick even on a Mac with little else open."""
    from core.inference.diffusion_auto_policy import family_bf16_components_gb
    from core.inference.diffusion_memory import (
        estimate_gguf_resident_mib,
        mac_memory_at_best,
        plan_diffusion_memory,
        unified_memory_shortfall,
    )
    from core.inference.diffusion_precision import resolve_te_quant_request
    from core.inference.diffusion_te_prequant import te_prequant_sources_for_base

    table = family_bf16_components_gb(fam, base)
    memory = mac_memory_at_best(target)
    if table is None or memory is None:
        return False
    mode, _auto = resolve_te_quant_request(None, getattr(fam, "te_quant_auto", None))
    if te_prequant_sources_for_base(fam, base, te_quant_mode = mode, target = target):
        companions = _HOSTED_COMPANIONS_MIB.get(fam.name)
        if companions is None:
            return False
    else:
        companions = int(sum(table[1:]) * 1000**3 / 1024**2) - _TABLE_ROUNDING_MIB
    plan = plan_diffusion_memory(
        target = target,
        device_memory = memory,
        model_dense_mib = estimate_gguf_resident_mib(gguf_bytes // 1024**2) + companions,
        companion_dense_mib = companions,
        runtime_headroom_mib = None,
    )
    return unified_memory_shortfall(plan)


def _native_holds(gguf_bytes: int) -> bool:
    """Whether the native engine keeps the image model in memory for every step."""
    from core.inference import diffusion_memory as dm

    total, _free = dm._system_memory_mib()
    if total is None:
        return False
    working_set, _in_use = dm._metal_working_set_mib()
    room = int(total) - dm.MAC_OTHER_USE_MIB
    if working_set is not None:
        room = min(room, int(working_set) - _ENGINE_GPU_MARGIN_MIB)
    return gguf_bytes // 1024**2 + _ENGINE_COMPUTE_MIB <= room


def _published_base(fam: DiffusionFamily, base_repo: str) -> bool:
    """The native engine loads the family's own encoder and VAE, so a custom base stays on PyTorch."""
    base = canonical_base(base_repo).lower()
    known = (fam.base_repo, *(fam.named_variant_bases or ()), *_MIRROR_UPSTREAM.values())
    return base in {k.lower() for k in known}


def gguf_outgrows_mac(
    fam: Optional[DiffusionFamily],
    repo_id: str,
    gguf_filename: Optional[str],
    *,
    model_kind: Optional[str],
    base_repo: Optional[str] = None,
    hf_token: Optional[str] = None,
    with_loras: bool = False,
    load_blocker: Optional[str] = None,
    allow_oversized: bool = False,
    allow_network: bool = True,
) -> bool:
    """True when an automatic load of this GGUF belongs on the native engine because PyTorch would refuse it here.
    ``load_blocker`` (``mlx_load_blocker``) names an option only PyTorch honours; ``allow_oversized`` is the user's
    Load anyway, which PyTorch never refuses. Anything unread answers False."""
    from core.inference.diffusion_memory import _unified_oversize_env

    off = os.environ.get(MAC_NATIVE_WHEN_SHORT_ENV, "").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    )
    if off or fam is None or model_kind != "gguf" or not gguf_filename or load_blocker:
        return False
    if allow_oversized or _unified_oversize_env():
        return False
    try:
        target = resolve_diffusion_device_target()
        if target.backend != "mps" or not family_sd_cpp_supported(fam):
            return False
        if getattr(fam, "single_file_is_pipeline", False):
            return False
        if (base_repo or "").strip() and not _published_base(fam, base_repo):
            return False
        if with_loras:
            from core.inference.diffusion_lora import supports_lora
            if not supports_lora(
                engine = "sd_cpp", family = fam.name, model_kind = "gguf", transformer_quant = None
            ):
                return False
        size = _gguf_bytes(repo_id, gguf_filename, hf_token, allow_network)
        base = resolve_base_repo(fam, base_repo or named_variant_base(fam, repo_id, gguf_filename))
        return bool(size) and _native_holds(size) and _outgrows(fam, base, size, target)
    except Exception as exc:  # noqa: BLE001 -- unread: PyTorch stays the engine
        logger.debug("mac native route: could not size %s: %s", repo_id, exc)
        return False
