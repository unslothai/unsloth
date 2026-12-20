# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MLX precision folders (2-bit/, 6-bit/, 8bit/) of one repo, offered as variants like GGUF quants."""

from __future__ import annotations

import os
import re
import threading
import time
from collections.abc import Callable, Iterator
from itertools import chain
from pathlib import Path
from typing import Optional

from hub.utils.snapshot_filters import (
    PRECISION_FOLDER_RE,
    resolve_snapshot_ignore_patterns_for_files,
    sibling_matches_ignore,
)
from loggers import get_logger

logger = get_logger(__name__)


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


def _refs_main_copy_unfinished(
    repo_id: str, repo_dir: Path, snapshot: Path, folder: Optional[str]
) -> bool:
    """A Studio fetch of *folder* (the whole repo for None) that started at this snapshot's commit
    and has not verified."""
    from hub.utils.download_manifest import read_manifest, verify_against_disk

    manifest = read_manifest("model", repo_id, folder, hub_cache = repo_dir.parent)
    return (
        manifest is not None
        and manifest.commit_hash == snapshot.name
        and not verify_against_disk(manifest, snapshot).ok
    )


def _cached_folder_copies(repo_id: str) -> Iterator[tuple[str, Path]]:
    """Trusted (folder, path) copies, best first and lazily, so a lookup stops at its folder.

    Per cache, the active one first: refs/main's copy, unless a Studio fetch of that folder at
    the same commit never finished; then the folder ledger, for a folder a later one-folder
    download left in an older snapshot."""
    from hub.utils.hf_cache_state import iter_repo_cache_dirs
    from hub.utils.snapshot_reuse import repo_cache_dir
    from utils.hf_cache_settings import active_hf_hub_cache

    seen: set[str] = set()
    active = repo_cache_dir("model", repo_id, active_hf_hub_cache())
    try:
        first = [(active, None)] if active.is_dir() else []
    except OSError:
        first = []
    candidates = chain(
        first,
        ((main.parent.parent, main) for main in cached_precision_snapshots(repo_id)),
        ((repo_dir, None) for repo_dir in iter_repo_cache_dirs("model", repo_id)),
    )
    for repo_dir, main in candidates:
        key = os.path.realpath(repo_dir)
        if key in seen:
            continue
        seen.add(key)
        yield from _repo_dir_copies(repo_id, repo_dir, main)


def _repo_dir_copies(
    repo_id: str,
    repo_dir: Path,
    main: Optional[Path] = None,
) -> Iterator[tuple[str, Path]]:
    from hub.utils.hf_cache_state import ref_snapshot_dir
    from hub.utils.precision_ledger import read_ledger, recorded_copy

    main = main or ref_snapshot_dir(repo_dir)
    if main is not None:
        yield from admitted_main_folders(repo_id, repo_dir, main).items()
    for folder, entry in read_ledger(repo_dir).items():
        path = recorded_copy(repo_dir, folder, entry)
        if path is not None and is_complete_precision_checkpoint(path):
            yield folder, path


def repo_dir_precision_folders(repo_id: str, repo_dir: Path) -> dict[str, Path]:
    """The folders one cache's copy of *repo_id* loads, by the rule ``_cached_folder_copies`` uses."""
    found: dict[str, Path] = {}
    for folder, path in _repo_dir_copies(repo_id, repo_dir):
        found.setdefault(folder, path)
    return found


_ROOT_WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".gguf", ".npz")
_NAMED_BITS = {"mxfp4": 4, "nvfp4": 4, "fp8": 8, "fp32": 32, "f32": 32}  # bf16, fp16, f16: 16


def _snapshots(repo_dir: Path) -> list[Path]:
    try:
        return [path for path in (repo_dir / "snapshots").iterdir() if path.is_dir()]
    except OSError:
        return []


def _holds_root_checkpoint(snapshot: Path) -> bool:
    try:
        names = [child.name for child in snapshot.iterdir() if child.is_file()]
    except OSError:
        return False
    if {"model_index.json", "modular_model_index.json"} & set(names):
        return True
    return "config.json" in names and any(n.lower().endswith(_ROOT_WEIGHT_SUFFIXES) for n in names)


def folder_only_precision_folders(repo_id: str, repo_dir: Path) -> Optional[dict[str, Path]]:
    """For one cache's copy holding precision folders and no root checkpoint in any revision, the
    folders a load opens (empty while none is loadable); None for every other repo."""
    from hub.utils.precision_ledger import read_ledger

    snapshots = _snapshots(repo_dir)
    if any(_holds_root_checkpoint(snapshot) for snapshot in snapshots):
        return None
    if not read_ledger(repo_dir) and not any(_holds_precision_folders(s) for s in snapshots):
        return None
    return repo_dir_precision_folders(repo_id, repo_dir)


def _holds_precision_folders(snapshot: Path) -> bool:
    try:
        return any(
            PRECISION_FOLDER_RE.fullmatch(child.name) and (child / "config.json").is_file()
            for child in snapshot.iterdir()
        )
    except OSError:
        return False


def stranded_root_snapshot(repo_id: str, repo_dir: Path) -> Optional[Path]:
    """The newest complete root checkpoint off refs/main, once a precision-folder download moved
    refs/main to a snapshot holding none; a bare id loads it, as GGUF loads its newest complete
    quant snapshot."""
    from hub.utils.hf_cache_state import ref_snapshot_dir, snapshot_selection_key

    main = ref_snapshot_dir(repo_dir)
    if main is None or _holds_root_checkpoint(main) or not _holds_precision_folders(main):
        return None
    for snapshot in sorted(_snapshots(repo_dir), key = snapshot_selection_key, reverse = True):
        if (
            snapshot != main
            and is_complete_precision_checkpoint(snapshot)
            and not _refs_main_copy_unfinished(repo_id, repo_dir, snapshot, None)
        ):
            return snapshot
    return None


def stranded_root(repo_id: str) -> Optional[Path]:
    """``stranded_root_snapshot`` in the cache a bare id resolves to."""
    from utils.utils import hf_cache_snapshot_dir_for_repo
    try:
        main = hf_cache_snapshot_dir_for_repo(repo_id)
        return main and stranded_root_snapshot(repo_id, main.parent.parent)
    except Exception as exc:  # noqa: BLE001 - an unreadable cache leaves the bare id as it was
        logger.debug("Could not look for a stranded root checkpoint of %s: %s", repo_id, exc)
        return None


def bare_root_snapshot(repo_id: str) -> Optional[Path]:
    """The snapshot a bare-id load of a root checkpoint opens."""
    from utils.utils import hf_cache_snapshot_dir_for_repo
    return stranded_root(repo_id) or hf_cache_snapshot_dir_for_repo(repo_id)


def _bits(folder: str) -> int:
    name = folder.lower().removeprefix("mlx").lstrip("-_")
    if match := re.match(r"([0-9]{1,2})[-_]?bit", name):
        return int(match.group(1))
    return _NAMED_BITS.get(name, 16)


def bare_load_precision_folder(repo_id: str) -> Optional[str]:
    """The cached folder a bare-id load opens when no cache holds a root checkpoint, as a bare
    GGUF id opens a cached quant."""
    from hub.utils.hf_cache_state import iter_repo_cache_dirs

    try:
        if any(
            _holds_root_checkpoint(snapshot)
            for repo_dir in iter_repo_cache_dirs("model", repo_id)
            for snapshot in _snapshots(repo_dir)
        ):
            return None
        folders = cached_precision_folders(repo_id)
    except Exception as exc:  # noqa: BLE001 - an unreadable cache leaves the bare id as it was
        logger.debug("No cached precision folder for %s: %s", repo_id, exc)
        return None
    return preferred_precision_folder(folders)


def preferred_precision_folder(folders) -> Optional[str]:
    """4-bit, else the nearest wider, else the nearest narrower: the folder a bare id means."""
    return min(folders, key = lambda f: (_bits(f) < 4, abs(_bits(f) - 4), f.lower()), default = None)


def cached_precision_folders(repo_id: str) -> dict[str, Path]:
    """Each precision folder's trusted cached copy (see ``_cached_folder_copies``). No network."""
    found: dict[str, Path] = {}
    for folder, path in _cached_folder_copies(repo_id):
        found.setdefault(folder, path)
    return found


def admitted_main_folders(repo_id: str, repo_dir: Path, snapshot: Path) -> dict[str, Path]:
    """Complete precision folders of *snapshot*, less any a Studio fetch left unfinished there."""
    try:
        folders = [p for p in snapshot.iterdir() if PRECISION_FOLDER_RE.fullmatch(p.name)]
    except OSError:
        return {}
    return {
        path.name: path
        for path in folders
        if is_complete_precision_checkpoint(path)
        and not _refs_main_copy_unfinished(repo_id, repo_dir, snapshot, path.name)
    }


def cached_precision_folder(repo_id: str, folder: str) -> Optional[Path]:
    """The cached ``<snapshot>/<folder>`` when it holds a complete checkpoint, else None. No network."""
    if not is_precision_folder(folder):
        return None
    wanted, folded = folder.strip(), None
    for name, path in _cached_folder_copies(repo_id):
        if name == wanted:
            return path
        if folded is None and name.lower() == wanted.lower():
            folded = path
    return folded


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

    _preserve_main_folders(repo_id)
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


def weights_stale(
    snapshot: Path,
    remote: dict[str, tuple[Optional[str], int]],
    *,
    local_hashes: Optional[Callable[[], dict[str, str]]] = None,
    missing_is_update: bool = True,
) -> bool:
    """Whether a Hub weight file (snapshot-relative name -> hash, size) is missing from *snapshot*
    or holds other bytes. A copy with no blob name is judged by *local_hashes* (its commit's Hub
    hashes); failing those, by size, which misses an equal-size requant rather than showing a phantom
    update. A file with no known hash is skipped."""
    for name, (sha, size) in remote.items():
        if not sha or not _snapshot_relative(name) or name.rpartition("/")[2].startswith("._"):
            continue
        local = snapshot / name
        try:
            local_size = local.stat().st_size
            # One hop: a repo blob may itself link to a shared Xet blob named by its Xet hash.
            blob = Path(os.readlink(local)) if local.is_symlink() else None
        except FileNotFoundError:
            if missing_is_update:
                return True
            continue
        except OSError:
            continue
        if blob is not None and blob.parent.name == "blobs" and _BLOB_NAME_RE.fullmatch(blob.name):
            local_sha: Optional[str] = blob.name
        else:
            local_sha = local_hashes().get(name) if local_hashes is not None else None
        if local_sha:
            if local_sha != sha:
                return True
        elif size and local_size != size:
            return True
    return False


def commit_hashes(
    repo_id: str,
    snapshot: Path,
    hf_token,
    prefix: str = "",
) -> Optional[Callable[[], dict[str, str]]]:
    """The Hub hashes of the commit *snapshot* is named for, under *prefix* and with it stripped,
    fetched on first use: what a copy without blob symlinks holds."""
    if not _BLOB_NAME_RE.fullmatch(snapshot.name):
        return None

    def hashes() -> dict[str, str]:
        from hub.services.models.gguf_variants import _snapshot_file_hashes
        every = _snapshot_file_hashes(repo_id, snapshot.name, hf_token)  # cached per commit
        return {n[len(prefix) :]: s for n, s in every.items() if n.startswith(prefix)}

    return hashes


_HUB_SIBLINGS: dict[tuple[str, str, str], tuple[list, float]] = {}
_HUB_SIBLINGS_LOCK = threading.Lock()
_HUB_SIBLINGS_TTL = 60.0


def _hub_siblings(repo_id: str, hf_token) -> list:
    """The Hub's ``main`` file list with hashes, cached for a minute like the GGUF variant plans."""
    from huggingface_hub import HfApi

    from hub.utils.hf_tokens import call_with_anonymous_retry
    from hub.utils.inventory_scan import token_fingerprint

    key = (os.environ.get("HF_ENDPOINT", ""), repo_id.lower(), token_fingerprint(hf_token))
    with _HUB_SIBLINGS_LOCK:
        hit = _HUB_SIBLINGS.get(key)
    if hit is not None and time.monotonic() - hit[1] < _HUB_SIBLINGS_TTL:
        return hit[0]
    info = call_with_anonymous_retry(
        lambda token: HfApi(token = token).model_info(repo_id, files_metadata = True, timeout = 5.0),
        hf_token,
    )
    siblings = list(info.siblings or ())
    with _HUB_SIBLINGS_LOCK:
        if len(_HUB_SIBLINGS) >= 256:
            _HUB_SIBLINGS.clear()
        _HUB_SIBLINGS[key] = (siblings, time.monotonic())
    return siblings


def root_checkpoint_update_available(
    repo_id: str,
    hf_token,
    snapshot: Optional[Path] = None,
) -> Optional[bool]:
    """Whether the cached root checkpoint a load opens differs from the Hub's ``main``: *snapshot*
    when the row pins one, else what the bare repo id resolves to. False offline or uncached; None
    when the Hub cannot answer, so a caller does not take a timeout for "no update"."""
    from utils.utils import hf_env_offline

    snapshot = snapshot or bare_root_snapshot(repo_id)
    if snapshot is None or not _has_config_and_weights(snapshot) or hf_env_offline():
        return False
    from hub.services.models.gguf_variants import hf_upstream_siblings
    from hub.utils.gguf_plan import sibling_sha256

    def root_weights(siblings: list) -> dict[str, tuple[Optional[str], int]]:
        # Only what a download fetches. A nested file (a drafter) counts only beside cached weights:
        # mlx-lm's own fetch takes a drafter folder's JSON but not its weights.
        skipped = resolve_snapshot_ignore_patterns_for_files(s.rfilename for s in siblings)
        return {
            s.rfilename: (sibling_sha256(s), s.size if isinstance(s.size, int) else 0)
            for s in siblings
            if s.rfilename.lower().endswith(".safetensors")
            and not sibling_matches_ignore(s.rfilename, skipped)
            and _snapshot_relative(s.rfilename)
            and ("/" not in s.rfilename or _holds_weights((snapshot / s.rfilename).parent))
        }

    try:
        siblings = _hub_siblings(repo_id, hf_token)
    except Exception:  # noqa: BLE001
        return None
    local = commit_hashes(repo_id, snapshot, hf_token)
    if weights_stale(snapshot, root_weights(siblings), local_hashes = local):
        return True
    # Under ModelScope, Hugging Face's own hashes catch an update the mirror has not taken yet.
    upstream = hf_upstream_siblings(repo_id)
    return bool(upstream) and weights_stale(
        snapshot, root_weights(upstream), local_hashes = local, missing_is_update = False
    )


def _preserve_main_folders(repo_id: str) -> None:
    """An unpinned Hub call moves refs/main: keep the folders it holds now reachable first."""
    from hub.utils.precision_ledger import preserve_main_folders
    from hub.utils.snapshot_reuse import repo_cache_dir
    from utils.hf_cache_settings import active_hf_hub_cache

    try:
        preserve_main_folders(repo_cache_dir("model", repo_id, active_hf_hub_cache()), repo_id)
    except Exception as exc:  # noqa: BLE001 - readers fall back to refs/main, as before the ledger
        logger.warning("Could not record cached precision folders of %s: %s", repo_id, exc)


def download_precision_folder(repo_id: str, folder: str, hf_token: Optional[str]) -> str:
    cached = cached_precision_folder(repo_id, folder)
    if cached is not None:
        return str(cached)
    from huggingface_hub import snapshot_download

    from hub.utils.hf_tokens import call_with_anonymous_retry
    from utils.hf_cache_settings import active_hf_hub_cache

    _preserve_main_folders(repo_id)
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
    # Unreachable, snapshot_download hands back whatever the cache holds, even a config.json alone
    # or a copy a Studio fetch left unfinished.
    snapshot = Path(snapshot)
    if not _has_config_and_weights(Path(path)) or _refs_main_copy_unfinished(
        repo_id, snapshot.parent.parent, snapshot, folder.strip()
    ):
        raise FileNotFoundError(f"{repo_id} has no checkpoint in its '{folder}' folder.")
    return path
