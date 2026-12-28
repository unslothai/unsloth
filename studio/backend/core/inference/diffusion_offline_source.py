# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Offline tokenizer loads must open the snapshot folder: transformers 5.x raises on repo ids offline."""

from __future__ import annotations

import os
from pathlib import Path, PurePosixPath
from typing import Any, Optional

# Any one locates the snapshot.
_PROBE_FILES = (
    "tokenizer_config.json",
    "processor_config.json",
    "preprocessor_config.json",
    "tokenizer.json",
)


def _offline_requested(local_files_only: bool) -> bool:
    if local_files_only:
        return True
    try:
        from huggingface_hub import constants
        return bool(constants.HF_HUB_OFFLINE)
    except Exception:  # noqa: BLE001 -- no hub library means nothing to redirect
        return False


def offline_snapshot_source(
    repo_id: Any,
    subfolder: Optional[str],
    *,
    local_files_only: bool,
    cache_dir: Optional[str] = None,
    revision: Optional[str] = None,
) -> Any:
    """Cached snapshot folder if offline and subfolder is cached, else repo_id."""
    if not isinstance(repo_id, str) or not repo_id or not _offline_requested(local_files_only):
        return repo_id
    try:
        if Path(repo_id).expanduser().is_dir():
            return repo_id
    except (OSError, ValueError):
        return repo_id
    try:
        from huggingface_hub import try_to_load_from_cache
    except Exception:  # noqa: BLE001
        return repo_id
    parts = PurePosixPath((subfolder or "").replace("\\", "/").strip("/")).parts
    for name in _PROBE_FILES:
        rel = "/".join((*parts, name))
        try:
            hit = try_to_load_from_cache(repo_id, rel, cache_dir = cache_dir, revision = revision)
        except Exception:  # noqa: BLE001 -- an invalid id or unreadable cache: keep the caller's source
            continue
        if not isinstance(hit, str):
            continue
        root = Path(hit).parent
        for _ in parts:
            root = root.parent
        if root.is_dir():
            return os.fspath(root)
    return repo_id


def offline_config_source(
    base: str,
    local_dir: Optional[str] = None,
    *,
    local_files_only: bool,
    revision: Optional[str] = None,
    subfolder: str = "transformer",
) -> str:
    """Offline, the folder with the base's denoiser config, else ``base``. After a cache folder change diffusers'
    ``from_single_file``, which ignores ``cache_dir``, looks in the old folder only and our own loaders in the new one."""
    from .diffusion import hub_cache_dir
    from .hub_reachability import hub_unreachable

    if not (local_files_only or hub_unreachable()):
        return base
    if local_dir and Path(local_dir, subfolder, "config.json").is_file():
        return str(local_dir)
    try:
        from huggingface_hub import try_to_load_from_cache
        hit = try_to_load_from_cache(
            base, f"{subfolder}/config.json", cache_dir = hub_cache_dir(), revision = revision
        )
    except Exception:  # noqa: BLE001 -- a local path or an unreadable cache: keep the caller's source
        return base
    return str(Path(hit).parents[1]) if isinstance(hit, str) else base


def tokenizer_snapshot_source(
    repo_id: Any,
    subfolder: Optional[str],
    *,
    local_files_only: bool,
    token: Any = None,
    cache_dir: Optional[str] = None,
    revision: Optional[str] = None,
) -> Any:
    """transformers 5.x drops token= when the subfolder has no config.json, so fetch first."""
    if (
        not isinstance(repo_id, str)
        or not repo_id
        or _offline_requested(local_files_only)
        or not subfolder
    ):
        return offline_snapshot_source(
            repo_id,
            subfolder,
            local_files_only = local_files_only,
            cache_dir = cache_dir,
            revision = revision,
        )
    try:
        if Path(repo_id).expanduser().is_dir():
            return repo_id
    except (OSError, ValueError):
        return repo_id
    from huggingface_hub import snapshot_download

    sub = PurePosixPath(subfolder.replace("\\", "/").strip("/")).as_posix()
    kwargs: dict[str, Any] = {"allow_patterns": [f"{sub}/*"], "cache_dir": cache_dir}
    if revision:
        kwargs["revision"] = revision
    if token:
        kwargs["token"] = token
    return snapshot_download(repo_id, **kwargs)


def _is_tokenizer_or_processor(type_hint: Any) -> bool:
    if not isinstance(type_hint, type):
        return False
    try:
        import transformers
    except Exception:  # noqa: BLE001
        return False
    bases = tuple(
        cls
        for cls in (
            getattr(transformers, "PreTrainedTokenizerBase", None),
            getattr(transformers, "ProcessorMixin", None),
        )
        if isinstance(cls, type)
    )
    return bool(bases) and issubclass(type_hint, bases)


def offline_component_sources(
    pipe: Any,
    *,
    local_files_only: bool,
    cache_dir: Optional[str] = None,
) -> dict[str, str]:
    if not _offline_requested(local_files_only):
        return {}
    specs = getattr(pipe, "_component_specs", None)
    if not isinstance(specs, dict):
        return {}
    overrides: dict[str, str] = {}
    for name, spec in specs.items():
        if getattr(spec, "default_creation_method", "from_pretrained") != "from_pretrained":
            continue
        if not _is_tokenizer_or_processor(getattr(spec, "type_hint", None)):
            continue
        repo_id = getattr(spec, "pretrained_model_name_or_path", None)
        source = offline_snapshot_source(
            repo_id,
            getattr(spec, "subfolder", None),
            local_files_only = local_files_only,
            cache_dir = cache_dir,
            revision = getattr(spec, "revision", None),
        )
        if source != repo_id:
            overrides[name] = source
    return overrides
