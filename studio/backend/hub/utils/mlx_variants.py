# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MLX precision folders (2-bit/, 6-bit/, 8bit/) of one repo, offered as variants like GGUF quants."""

from __future__ import annotations

import os
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Optional

from hub.utils.snapshot_filters import (
    PRECISION_FOLDER_RE,
    resolve_snapshot_ignore_patterns_for_files,
    sibling_matches_ignore,
)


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
    try:
        return (path / "config.json").is_file() and any(
            weight.is_file() and not is_appledouble_metadata(weight)
            for weight in path.glob("*.safetensors")
        )
    except OSError:
        return False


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


# HF cache blob names: sha256 for LFS files, the git etag (sha1) otherwise.
_BLOB_NAME_RE = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")


def _snapshot_relative(name: str) -> bool:
    """Hub file names are POSIX-relative; anything else must not be joined onto a snapshot."""
    return (
        bool(name)
        and not (set(name) & {"\\", ":", "\x00"})
        and not name.startswith("/")
        and ".." not in name.split("/")
    )


def _holds_weights(folder: Path) -> bool:
    from utils.paths.path_utils import any_not_appledouble_metadata
    try:
        return any_not_appledouble_metadata(folder.glob("*.safetensors"))
    except OSError:
        return False


def weights_stale(snapshot: Path, remote: dict[str, tuple[Optional[str], int]]) -> bool:
    """Whether a Hub weight file (snapshot-relative name -> hash, size) is missing from *snapshot*
    or holds other bytes. A copy with no blob name is judged by size, so an equal-size requant is
    missed rather than shown as a phantom update; a file with no known hash is skipped."""
    for name, (sha, size) in remote.items():
        if not sha or not _snapshot_relative(name) or name.rpartition("/")[2].startswith("._"):
            continue
        local = snapshot / name
        try:
            local_size = local.stat().st_size
            # One hop: a repo blob may itself link to a shared Xet blob named by its Xet hash.
            blob = Path(os.readlink(local)) if local.is_symlink() else None
        except FileNotFoundError:
            return True
        except OSError:
            continue
        if blob is not None and blob.parent.name == "blobs" and _BLOB_NAME_RE.fullmatch(blob.name):
            if blob.name != sha:
                return True
        elif size and local_size != size:
            return True
    return False


def root_checkpoint_update_available(
    repo_id: str,
    hf_token,
    snapshot: Optional[Path] = None,
) -> Optional[bool]:
    """Whether the cached root checkpoint a load opens differs from the Hub's ``main``: *snapshot*
    when the row pins one, else what the bare repo id resolves to. False offline or uncached; None
    when the Hub cannot answer, so a caller does not take a timeout for "no update"."""
    from utils.utils import hf_cache_snapshot_dir_for_repo, hf_env_offline

    snapshot = snapshot or hf_cache_snapshot_dir_for_repo(repo_id)
    if snapshot is None or not _has_config_and_weights(snapshot) or hf_env_offline():
        return False
    from huggingface_hub import HfApi

    from hub.utils.gguf_plan import sibling_sha256
    from hub.utils.hf_tokens import call_with_anonymous_retry

    try:
        info = call_with_anonymous_retry(
            lambda token: HfApi(token = token).model_info(repo_id, files_metadata = True, timeout = 5.0),
            hf_token,
        )
    except Exception:  # noqa: BLE001
        return None
    siblings = list(info.siblings or ())
    # Only what a download fetches. A nested file (a drafter) counts only beside cached weights:
    # mlx-lm's own fetch takes a drafter folder's JSON but not its weights.
    skipped = resolve_snapshot_ignore_patterns_for_files(s.rfilename for s in siblings)
    return weights_stale(
        snapshot,
        {
            s.rfilename: (sibling_sha256(s), s.size if isinstance(s.size, int) else 0)
            for s in siblings
            if s.rfilename.lower().endswith(".safetensors")
            and not sibling_matches_ignore(s.rfilename, skipped)
            and _snapshot_relative(s.rfilename)
            and ("/" not in s.rfilename or _holds_weights((snapshot / s.rfilename).parent))
        },
    )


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
