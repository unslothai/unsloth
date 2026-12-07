# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MLX precision folders (2-bit/, 6-bit/, 8bit/) of one repo, offered as variants like GGUF quants."""

from __future__ import annotations

import os
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Optional

from hub.utils.snapshot_filters import PRECISION_FOLDER_RE


def looks_like_mlx_repo(model_id: str) -> bool:
    """``mlx-community/`` or a whole ``MLX`` name segment; mirrored by the frontend's isMlxId."""
    if model_id.lower().startswith("mlx-community/"):
        return True
    tail = model_id.split("/")[-1]
    return "MLX" in re.split(r"[-_.]", tail.upper())


def is_precision_folder(variant: Optional[str]) -> bool:
    return bool(variant) and PRECISION_FOLDER_RE.fullmatch(str(variant).strip()) is not None


def cached_precision_snapshots(repo_id: str) -> Iterator[Path]:
    """The main snapshot in each known Hub cache, with the active cache first."""
    from hub.utils.hf_cache_state import iter_repo_cache_dirs, ref_snapshot_dir
    from utils.utils import hf_cache_snapshot_dir_for_repo

    primary = hf_cache_snapshot_dir_for_repo(repo_id)
    if primary is not None:
        yield primary
    for repo_dir in iter_repo_cache_dirs("model", repo_id):
        snapshot = ref_snapshot_dir(repo_dir)
        if snapshot is not None and snapshot != primary:
            yield snapshot


def cached_precision_folder(repo_id: str, folder: str) -> Optional[Path]:
    """The cached ``<snapshot>/<folder>`` when it holds a complete checkpoint, else None. No network."""
    if not is_precision_folder(folder):
        return None
    for snapshot in cached_precision_snapshots(repo_id):
        path = snapshot / folder.strip()
        if is_complete_precision_checkpoint(path):
            return path
    return None


def _has_config_and_weights(path: Path) -> bool:
    from utils.paths.path_utils import is_appledouble_metadata
    return (path / "config.json").is_file() and any(
        weight.is_file() and not is_appledouble_metadata(weight)
        for weight in path.glob("*.safetensors")
    )


def is_complete_precision_checkpoint(path: Path) -> bool:
    from utils.utils import checkpoint_directory_is_complete

    # The completeness scan finds nothing torn in a folder with no weights at all.
    return _has_config_and_weights(path) and checkpoint_directory_is_complete(path)


def precision_folder_config_dir(
    repo_id: str, folder: str, hf_token: Optional[str]
) -> Optional[Path]:
    """Local dir of ``<folder>/config.json`` (fetched alone); None if absent or a GGUF name."""
    if not is_precision_folder(folder):
        return None
    cached = cached_precision_folder(repo_id, folder)
    if cached is not None:
        return cached
    from huggingface_hub import hf_hub_download

    from hub.utils.hf_tokens import call_with_anonymous_retry
    from utils.hf_cache_settings import active_hf_hub_cache

    from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError

    try:
        config_path = call_with_anonymous_retry(
            lambda token: hf_hub_download(
                repo_id,
                f"{folder}/config.json",
                token = token,
                cache_dir = active_hf_hub_cache(),
            ),
            hf_token,
        )
    except EntryNotFoundError as exc:
        # Only "no such file" means no folder: any other failure must not load the root instead.
        if isinstance(exc, LocalEntryNotFoundError):
            raise
        return None
    return Path(config_path).parent


def download_precision_folder(repo_id: str, folder: str, hf_token: Optional[str]) -> str:
    cached = cached_precision_folder(repo_id, folder)
    if cached is not None:
        return str(cached)
    from huggingface_hub import snapshot_download

    from hub.utils.hf_tokens import call_with_anonymous_retry
    from utils.hf_cache_settings import active_hf_hub_cache

    snapshot = call_with_anonymous_retry(
        lambda token: snapshot_download(
            repo_id,
            allow_patterns = [f"{folder}/*"],
            token = token,
            cache_dir = active_hf_hub_cache(),
        ),
        hf_token,
    )
    path = os.path.join(snapshot, folder)
    # Offline, snapshot_download hands back whatever the cache holds, even a config.json alone.
    if not _has_config_and_weights(Path(path)):
        raise FileNotFoundError(f"{repo_id} has no checkpoint in its '{folder}' folder.")
    return path
