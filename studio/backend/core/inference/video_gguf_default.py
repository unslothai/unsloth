# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The denoiser a bare video GGUF repo id means when no .gguf file is named (an API load, or Auto with no pick).

The Video page always sends a file; a bare ``unsloth/MiniMax-H3-GGUF`` used to fail at once ("pick one of its .gguf
files"). This names the file the model picker would default to: the repo's default scope (``default_gguf_scope``: a
curated default subdirectory such as LTX-2.5's ``distilled/``, else the root files), denoisers only (never a text
encoder, VAE or projector the repo also ships), ranked by the shared ``pick_best_gguf`` order. Whether that pick fits
this host is judged by the load's own memory checks, which refuse with the reason. Must import nothing heavy."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Iterable, Optional

from loggers import get_logger

logger = get_logger(__name__)

# Folders and name fragments of companion files a video GGUF repo ships beside its denoisers.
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


def bare_gguf_repo(repo_id: Optional[str]) -> bool:
    """A ``*-GGUF`` repo id (remote, or a local copy whose folder keeps that name)."""
    text = str(repo_id or "").strip().rstrip("/\\")
    return bool(text) and text.lower().endswith("-gguf")


def _is_denoiser_name(path: str, h3_task: Optional[str]) -> bool:
    rel = path.replace("\\", "/")
    parts = [p for p in rel.split("/") if p]
    if not parts or not parts[-1].lower().endswith(".gguf"):
        return False
    name = parts[-1].lower()
    if name.startswith("minimax_h3_"):
        from .video_minimax_h3 import H3_TASK_REFERENCES

        # fl2va serves text-to-video and keyframes (the default task); ref2va only reference video.
        want = (
            "minimax_h3_ref2va"
            if (h3_task or "").strip().lower() == H3_TASK_REFERENCES
            else "minimax_h3_fl2va"
        )
        return name.startswith(want)
    if any(p.lower() in _COMPANION_DIRS for p in parts[:-1]):
        return False
    return not any(token in name for token in _COMPANION_TOKENS)


def _first_split_shard_only(names: Iterable[str]) -> list[str]:
    import re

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
    """The default denoiser among a repo's file names (repo-relative), or None."""
    from hub.utils.gguf import default_gguf_scope, pick_best_gguf

    names = _first_split_shard_only(
        n for n in (str(f) for f in filenames) if _is_denoiser_name(n, h3_task)
    )
    if not names:
        return None
    scope = default_gguf_scope(names, repo_id)
    return pick_best_gguf(list(scope)) or pick_best_gguf(names)


def _local_names(root: Path) -> list[str]:
    from hub.utils.gguf import iter_gguf_files
    return [p.relative_to(root).as_posix() for p in iter_gguf_files(root, recursive = True)]


def _cached_names(repo_id: str) -> list[str]:
    """.gguf names already in the Hub cache (every snapshot), for an offline load."""
    try:
        from huggingface_hub import constants

        folder = (
            Path(constants.HF_HUB_CACHE) / ("models--" + repo_id.replace("/", "--")) / "snapshots"
        )
        out: list[str] = []
        if folder.is_dir():
            for snap in folder.iterdir():
                for name in _local_names(snap):
                    if name not in out:
                        out.append(name)
        return out
    except Exception:  # noqa: BLE001 -- no cache, no names
        return []


def resolve_default_video_gguf(
    repo_id: Optional[str],
    *,
    hf_token: Optional[str] = None,
    local_files_only: bool = False,
    h3_task: Optional[str] = None,
) -> Optional[str]:
    """The .gguf a bare video GGUF repo (or local folder of GGUFs) loads by default, else None. Never raises."""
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
            except Exception as exc:  # noqa: BLE001 -- offline / gated: fall back to the cache
                logger.info(
                    "video.gguf_default: could not list %s (%s); reading the cache",
                    repo_id,
                    type(exc).__name__,
                )
        if not names:
            names = _cached_names(str(repo_id))
        return pick_default_denoiser(str(repo_id), names, h3_task = h3_task)
    except Exception as exc:  # noqa: BLE001 -- no default: the load's own validation answers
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
    """(gguf_filename, model_kind) for a load request: a bare ``*-GGUF`` repo with no file named and no explicit
    non-GGUF kind gets its default denoiser and kind ``gguf``; anything else comes back unchanged."""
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
