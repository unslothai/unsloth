# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Default denoiser for a bare video GGUF repo id. Must import nothing heavy."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Iterable, Optional

from loggers import get_logger
from utils.host_memory import SYSTEM_RAM_MIB

logger = get_logger(__name__)

_COMPANION_DIRS = frozenset(
    {
        "text_encoders",
        "text_encoder",
        "text_encoder_2",
        "vae",
        "vaes",
        "clip",
        "clip_vision",
        "encoders",
        "latent_upscale_models",
        "loras",
        "upscalers",
    }
)
_COMPANION_TOKENS = (
    "text_encoder",
    "text-encoder",
    "umt5",
    "t5xxl",
    "qwen",
    "gemma",
    "llava",
    "mmproj",
    "clip",
    "vae",
    "vocoder",
    "upscaler",
    "upsampler",
)


_H3_DEFAULT_FILES = {
    "fl2va": ("minimax_h3_fl2va_pruned-UD-Q3_K_XL.gguf", "minimax_h3_fl2va_pruned-Q4_K.gguf"),
    "ref2va": ("minimax_h3_ref2va_pruned-Q3_K.gguf", "minimax_h3_ref2va_pruned-Q4_K.gguf"),
}
_H3_REPO = "unsloth/MiniMax-H3-GGUF"
H3_LARGER_DEFAULT_ENV = "UNSLOTH_VIDEO_H3_GGUF_Q4K"
# Whole-PC RAM: 33 GiB of files with Q4_K, 3 for the render, 6 for the system.
_H3_LARGER_RAM_GIB = 42.0
# A Radeon sharing the RAM keeps a text encoder copy there too.
_H3_LARGER_SHARED_RAM_GIB = 59.0
_H3_LARGER_SHARED_UNMAPPED_RAM_GIB = 64.0
# Files mapped from disk: only the denoiser has to stay in RAM.
_H3_LARGER_MAPPED_RAM_GIB = 28.0
_H3_LARGER_CARD_GIB = 11.0
_H3_SYSTEM_BYTES = SYSTEM_RAM_MIB << 20


def _h3_larger_file_allowed(larger: str) -> bool:
    if (os.environ.get(H3_LARGER_DEFAULT_ENV) or "").strip().lower() in ("0", "off", "false", "no"):
        return False
    try:
        from .sd_cpp_args import _runs_on_apple_metal

        if _runs_on_apple_metal():
            return True
        from .diffusion_device import resolve_diffusion_device_target

        backend = resolve_diffusion_device_target().backend
        if backend == "cpu":
            from .video import h3_gguf_takes_vulkan_card
            return h3_gguf_takes_vulkan_card(_H3_REPO, larger)
        return backend == "rocm"
    except Exception as exc:  # noqa: BLE001 -- unreadable hardware keeps the smaller file
        logger.debug("video.gguf_default: device not read (%s)", type(exc).__name__)
        return False


def _h3_larger_file_fits() -> bool:
    try:
        from utils.host_memory import host_ram_capacity_mib

        from .host_pinning import device_integrated_status

        ram = (host_ram_capacity_mib() or 0) / 1024
        from .sd_cpp_args import _runs_on_apple_metal

        if _runs_on_apple_metal():
            # Read without PyTorch; an M5 Max peaked at 28.8 GiB, 1.8 above the smaller file.
            return ram >= _H3_LARGER_RAM_GIB
        from .diffusion_device import resolve_diffusion_device_target

        if resolve_diffusion_device_target().backend == "cpu":
            return _h3_larger_file_fits_vulkan(ram)
        shares_ram = device_integrated_status()
        if shares_ram is not False:
            if shares_ram is not True or ram < _H3_LARGER_SHARED_RAM_GIB:
                return False
            if ram >= _H3_LARGER_SHARED_UNMAPPED_RAM_GIB:
                return True
            from .video_minimax_h3 import h3_mapping_radeon_shares_ram

            return h3_mapping_radeon_shares_ram() is True

        import torch

        if torch.cuda.get_device_properties(0).total_memory < _H3_LARGER_CARD_GIB * 1024**3:
            return False
        if ram >= _H3_LARGER_RAM_GIB:
            return True
        from .sd_cpp_args import vulkan_pageable_offload
        from .sd_cpp_backend import _pin_moved
        from .sd_cpp_engine import find_sd_cpp_binary
        from .video_minimax_h3 import _h3_gguf_maps_from_disk

        if ram < _H3_LARGER_MAPPED_RAM_GIB or not _h3_gguf_maps_from_disk(int(ram * 1024**3)):
            return False
        # The loader maps files only with a pageable-offload build; it replaces its own older one.
        binary = find_sd_cpp_binary()
        return not binary or vulkan_pageable_offload(binary) or _pin_moved(binary, "vulkan")
    except Exception as exc:  # noqa: BLE001 -- unreadable hardware keeps the smaller file
        logger.debug("video.gguf_default: hardware not read (%s)", type(exc).__name__)
        return False


def _h3_larger_file_fits_vulkan(ram: float) -> bool:
    if ram < _H3_LARGER_MAPPED_RAM_GIB:
        return False
    from .video import _h3_vulkan_card

    card = _h3_vulkan_card()
    if card is None or not card.amd or not card.renders:
        return False
    if card.shares_ram:
        return ram >= _H3_LARGER_SHARED_RAM_GIB
    if card.total_bytes < _H3_LARGER_CARD_GIB * 1024**3:
        return False
    return ram >= _H3_LARGER_RAM_GIB or card.maps


def _h3_file(names: Iterable[str], wanted: str) -> Optional[str]:
    return next(
        (n for n in names if n.replace("\\", "/").rsplit("/", 1)[-1].lower() == wanted.lower()),
        None,
    )


def _h3_task_of(name: str) -> Optional[str]:
    leaf = str(name).replace("\\", "/").rsplit("/", 1)[-1].lower()
    return next((task for task in _H3_DEFAULT_FILES if leaf.startswith(f"minimax_h3_{task}")), None)


def _h3_unusable(name: str) -> bool:
    """Plain Q2_K breaks the picture, and the sound with references; UD-Q2_K_XL is fine."""
    return name.lower().endswith("-q2_k.gguf")


def _h3_pick(pool: list[str], task: str) -> Optional[str]:
    from hub.utils.gguf import pick_best_gguf

    smaller, larger = (_h3_file(pool, wanted) for wanted in _H3_DEFAULT_FILES[task])
    if smaller and larger:
        return larger if _h3_larger_file_allowed(larger) and _h3_larger_file_fits() else smaller
    # Q2 is visibly worse, so it is taken only when nothing else is left.
    better = [n for n in pool if "q2_k" not in n.lower()]
    return smaller or larger or pick_best_gguf(better) or pick_best_gguf(pool)


def _h3_refused(repo_id: str, name: str, system_bytes: int) -> bool:
    from .video import h3_gguf_host_fit
    fit = h3_gguf_host_fit(repo_id, name, local_files_only = True, system_bytes = system_bytes)
    return bool(fit and fit.refusal)


def h3_default_file(
    names: Iterable[str],
    h3_task: Optional[str] = None,
    repo_id: Optional[str] = None,
    on_disk: Iterable[str] = (),
) -> Optional[str]:
    task = (h3_task or "").strip().lower() or "fl2va"
    names = _first_split_shard_only(n for n in names if _h3_task_of(n) == task)
    if not names:
        return None
    names = [n for n in names if not _h3_unusable(n)] or names
    if repo_id and Path(repo_id).expanduser().is_dir():
        held = list(names)
    else:
        ready = {
            n.replace("\\", "/").lower()
            for n in (*on_disk, *(_cached_names(repo_id) if repo_id else ()))
        }
        held = [n for n in names if n.replace("\\", "/").lower() in ready]
    for system_bytes in (_H3_SYSTEM_BYTES, 0):
        left = list(held)
        while left and (pick := _h3_pick(left, task)):
            if not (repo_id and _h3_refused(repo_id, pick, system_bytes)):
                return pick
            left.remove(pick)
    return _h3_pick(names, task)


def _ltx2_q4(pick: Optional[str], names: Iterable[str]) -> Optional[str]:
    """LTX-2's UD-Q2_K_XL leads the general order, but keeps the prompt and sound layers in 2 bits."""
    if not re.search(r"(^|[/\\])ltx-2-19b-\w+-UD-Q2_K_XL\.gguf$", pick or "", re.IGNORECASE):
        return pick
    wanted = re.sub(r"UD-Q2_K_XL", "Q4_K_M", pick, flags = re.IGNORECASE).lower()
    return next((name for name in names if name.lower() == wanted), pick)


def default_for_this_pc(
    pick: Optional[str],
    names: Iterable[str],
    repo_id: Optional[str] = None,
) -> Optional[str]:
    names = list(names)
    if not pick or not _h3_task_of(pick):
        return _ltx2_q4(pick, names)
    return (
        h3_default_file(names, "fl2va", repo_id)
        or h3_default_file(names, "ref2va", repo_id)
        or pick
    )


def bare_gguf_repo(repo_id: Optional[str]) -> bool:
    text = str(repo_id or "").strip().rstrip("/\\")
    return bool(text) and text.lower().endswith("-gguf")


def _is_denoiser_name(path: str, h3_task: Optional[str]) -> bool:
    rel = path.replace("\\", "/")
    parts = [p for p in rel.split("/") if p]
    if not parts or not parts[-1].lower().endswith(".gguf"):
        return False
    name = parts[-1].lower()
    if name.startswith("minimax_h3_"):
        return _h3_task_of(name) == ((h3_task or "").strip().lower() or "fl2va")
    if any(p.lower() in _COMPANION_DIRS for p in parts[:-1]):
        return False
    return not any(token in name for token in _COMPANION_TOKENS)


def _first_split_shard_only(names: Iterable[str]) -> list[str]:
    shard = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)
    out = []
    for name in names:
        m = shard.search(name)
        if m and int(m.group(1)) != 1:
            continue
        out.append(name)
    return out


def pick_default_denoiser(
    repo_id: str,
    filenames: Iterable[str],
    *,
    h3_task: Optional[str] = None,
) -> Optional[str]:
    from hub.utils.gguf import default_gguf_scope, pick_best_gguf

    names = _first_split_shard_only(
        n for n in (str(f) for f in filenames) if _is_denoiser_name(n, h3_task)
    )
    if not names:
        return None
    if h3 := h3_default_file(names, h3_task, repo_id):
        return h3
    scope = default_gguf_scope(names, repo_id)
    return _ltx2_q4(pick_best_gguf(list(scope)) or pick_best_gguf(names), names)


def _local_names(root: Path) -> list[str]:
    from hub.utils.gguf import iter_gguf_files
    return [p.relative_to(root).as_posix() for p in iter_gguf_files(root, recursive = True)]


def _cached_names(repo_id: str) -> list[str]:
    # The import-time HF_HUB_CACHE goes stale when the folder moves.
    try:
        from hub.utils.gguf import iter_hf_cache_snapshots

        out: list[str] = []
        for snap in iter_hf_cache_snapshots(repo_id):
            for name in _local_names(snap):
                # A snapshot link can outlive its deleted blob.
                if name not in out and (snap / name).is_file():
                    out.append(name)
        return out
    except Exception:  # noqa: BLE001
        return []


def keep_files_on_disk(
    repo_id: str,
    pick: Optional[str],
    held: Iterable[str],
    *,
    h3_task: Optional[str] = None,
) -> Optional[str]:
    """A PC holding only LTX-2's UD-Q2_K_XL, or only files outside a repo's default folder, keeps them."""
    from hub.utils.gguf import default_gguf_subdir

    held = list(held)
    if pick in held:
        return pick
    ltx2_ud = re.sub(r"(ltx-2-19b-\w+)-Q4_K_M\.gguf$", r"\1-UD-Q2_K_XL.gguf", pick or "")
    if ltx2_ud in held:
        return ltx2_ud
    if not default_gguf_subdir(repo_id):
        return pick
    return pick_default_denoiser(repo_id, held, h3_task = h3_task) or pick


def resolve_default_video_gguf(
    repo_id: Optional[str],
    *,
    hf_token: Optional[str] = None,
    local_files_only: bool = False,
    h3_task: Optional[str] = None,
) -> Optional[str]:
    if not repo_id:
        return None
    try:
        local = Path(os.path.expanduser(str(repo_id)))
        if local.is_dir():
            return pick_default_denoiser(str(repo_id), _local_names(local), h3_task = h3_task)
        if not bare_gguf_repo(repo_id):
            return None
        names: list[str] = []
        if not local_files_only:
            try:
                from huggingface_hub import HfApi
                names = [
                    n
                    for n in HfApi(token = hf_token).list_repo_files(str(repo_id))
                    if n.lower().endswith(".gguf")
                ]
            except Exception as exc:  # noqa: BLE001 -- offline or gated
                logger.info(
                    "video.gguf_default: could not list %s (%s); reading the cache",
                    repo_id,
                    type(exc).__name__,
                )
        if not names:
            names = _cached_names(str(repo_id))
        pick = pick_default_denoiser(str(repo_id), names, h3_task = h3_task)
        return pick and keep_files_on_disk(
            str(repo_id), pick, _cached_names(str(repo_id)), h3_task = h3_task
        )
    except Exception as exc:  # noqa: BLE001 -- None defers to the load's validation
        logger.info("video.gguf_default: no default for %s (%s)", repo_id, type(exc).__name__)
        return None


def fill_default_video_gguf(
    repo_id: Optional[str],
    gguf_filename: Optional[str],
    model_kind: Optional[str],
    *,
    hf_token: Optional[str] = None,
    local_files_only: bool = False,
    h3_task: Optional[str] = None,
) -> tuple[Optional[str], Optional[str]]:
    kind = (model_kind or "").strip().lower()
    if gguf_filename or kind not in ("", "auto", "gguf") or not bare_gguf_repo(repo_id):
        return gguf_filename, model_kind
    pick = resolve_default_video_gguf(
        repo_id, hf_token = hf_token, local_files_only = local_files_only, h3_task = h3_task
    )
    if not pick:
        return gguf_filename, model_kind
    logger.info("video.gguf_default: %s names no .gguf file; loading its default %s", repo_id, pick)
    return pick, "gguf"
