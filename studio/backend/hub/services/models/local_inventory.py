# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations


import asyncio
import concurrent.futures
import contextvars
import hashlib
import math
import os
import re
import stat
import threading
import time
from functools import lru_cache
from itertools import islice
from pathlib import Path
from typing import Collection, Iterable, List, NamedTuple, Optional

from loggers import get_logger
from utils.scan_listing import (
    ScanEntry,
    folder_entries,
    scan_exists,
    scan_is_dir,
    scan_resolve,
    scan_stat,
    tree_entries,
)
from utils.scan_memo import in_scan_memo, memoized

from hub.schemas.inventory import LocalModelInfo, LocalModelListResponse, ModelFormat
from hub.storage.scan_folders import (
    add_scan_folder_with_status,
    list_scan_folders,
    remove_scan_folder,
)
from hub.utils import download_manifest, gguf, inventory_scan as hf_cache_scan
from hub.utils import partial_verdict_cache
from hub.utils.companion_assets import forget_local_folders
from hub.utils.host_paths import scrub_paths, short_path_for_log
from hub.utils.paths import (
    hermes_model_dirs,
    hf_default_cache_dir,
    legacy_hf_cache_dir,
    lmstudio_model_dirs,
    normalize_path,
    ollama_model_dirs,
    omlx_model_dirs,
    outputs_root,
    path_is_same_or_child,
    studio_root,
)
from hub.services.models import common as model_common
from hub.services.models.hermes import scan_hermes_dir
from hub.services.models.ollama import scan_ollama_dir
from utils.checkpoint_config import has_checkpoint_config, read_checkpoint_config
from utils.hidden_models import is_hidden_model
from utils.paths.path_utils import is_appledouble_metadata
from utils.paths.scan_folder_health import (
    annotate_scan_folders,
    clear_scan_slow,
    note_scan_folder_scanned,
    record_scan_failure,
    record_scan_slow,
    refresh_failed_scan_folders,
)
from utils.paths.storage_roots import share_outside_account

logger = get_logger(__name__)
_MAX_MODELS_PER_CUSTOM_FOLDER = 200
_MAX_CUSTOM_FOLDER_ENTRIES = 2000
_MODEL_SIGNAL_PROBE_LIMIT = 200


class _LocalInventorySources(NamedTuple):
    hf_cache_dir: Path
    legacy_hf: Path
    hf_default: Path
    lm_dirs: tuple[Path, ...]
    ollama_dirs: tuple[Path, ...]
    hermes_dirs: tuple[Path, ...]
    known_hf_caches: tuple[Path, ...]
    omlx_dirs: tuple[Path, ...] = ()


_LocalInventoryKey = tuple[str, _LocalInventorySources, tuple[str, ...], int, bool]
_local_inventory_flights: dict[
    tuple[asyncio.AbstractEventLoop, _LocalInventoryKey], asyncio.Task[LocalModelListResponse]
] = {}


# Retry superseded scans only so many times; past this the endpoint must answer.
_LOCAL_INVENTORY_MAX_ATTEMPTS = 8


class _LocalCacheChanged(RuntimeError):
    def __init__(self, response: LocalModelListResponse) -> None:
        super().__init__("local inventory sources changed during the scan")
        # Lets the attempt cap serve the freshest scan.
        self.response = response


LocalModelSource = model_common.LocalModelSource
_is_model_directory = model_common._is_model_directory
_local_inventory_id = model_common._local_inventory_id
_local_model_info = model_common._local_model_info
_capabilities_for_format = model_common._capabilities_for_format
_apply_format_aware_partial = model_common._apply_format_aware_partial
_classify_local_path = model_common._classify_local_path
_is_main_gguf_filename = model_common._is_main_gguf_filename
_is_transformers_bin_weight_file = model_common._is_transformers_bin_weight_file
_prefer_complete_larger = model_common._prefer_complete_larger
_gguf_variant_state_summary = model_common._gguf_variant_state_summary
_is_diffusers_pipeline_dir = model_common._is_diffusers_pipeline_dir


def _prequant_stands_in(model_id: str, snapshot: Optional[Path]) -> bool:
    from core.inference.diffusion_prequant import cached_hosted_files_are_the_model
    return cached_hosted_files_are_the_model(model_id, snapshot)


def _account_access():
    """Lazy import: the CLI reads this inventory without FastAPI, which account_access needs."""
    from hub.services.models import account_access
    return account_access


def _http_error(status_code: int, detail: str):
    from fastapi import HTTPException
    return HTTPException(status_code = status_code, detail = detail)


def _is_image_lora_file(path: Path) -> bool:
    from core.inference.diffusion_lora import is_image_lora_file
    return is_image_lora_file(path)


def _is_immediate_model_weight_file(path: Path) -> bool:
    if is_appledouble_metadata(path):
        return False
    suffix = path.suffix.lower()
    if suffix in (".safetensors", ".gguf") and _is_image_lora_file(path):
        return False
    if suffix == ".safetensors":
        return True
    if suffix == ".gguf":
        return _is_main_gguf_filename(path.name)
    if suffix == ".bin":
        return _is_transformers_bin_weight_file(path)
    return False


def _has_immediate_model_weight(
    path: Path, *, probe_limit: int = _MODEL_SIGNAL_PROBE_LIMIT
) -> bool:
    try:
        # Not folder_entries(): a folder that is no model can be huge.
        with os.scandir(path) as entries:
            for entry in map(ScanEntry, islice(entries, probe_limit)):
                try:
                    if _is_immediate_model_weight_file(entry.path) and entry.is_file():
                        return True
                except OSError:
                    continue
    except OSError:
        return False
    return False


def _has_immediate_model_signal(
    path: Path, *, probe_limit: int = _MODEL_SIGNAL_PROBE_LIMIT
) -> bool:
    try:
        if scan_exists(path / "config.json") or scan_exists(path / "adapter_config.json"):
            return True
    except OSError:
        return False
    if _is_diffusers_pipeline_dir(path):
        return True
    return _has_immediate_model_weight(path, probe_limit = probe_limit)


def _is_model_directory_for_scan(path: Path, *, entry_limit: int | None) -> bool:
    if _is_diffusers_pipeline_dir(path):
        return True
    if entry_limit is None:
        return _is_model_directory(path)
    try:
        has_config = has_checkpoint_config(path) or scan_exists(path / "adapter_config.json")
    except OSError:
        return False
    return has_config and _has_immediate_model_weight(path)


_MAX_NESTED_SCAN_DEPTH = 8
_MAX_NESTED_SCAN_DIRS = 500
_MAX_NESTED_SCAN_ENTRIES = 20000
# blobs: an Ollama store's content-addressed files, never a model folder.
_NESTED_SCAN_SKIP_NAMES = frozenset({"ollama_links", "node_modules", "__pycache__", "blobs"})


def _is_plain_dir_entry(entry: os.DirEntry) -> bool:
    if not entry.is_dir(follow_symlinks = False):
        return False
    # Pre-3.12 junctions look like dirs; OneDrive placeholders are real folders and stay walkable.
    tag = getattr(entry.stat(follow_symlinks = False), "st_reparse_tag", 0)
    return tag != _IO_REPARSE_TAG_MOUNT_POINT


def is_loadable_model_dir(path: Path) -> bool:
    """A config with no weights beside it is not loadable: its model may sit a level down."""
    return _is_diffusers_pipeline_dir(path) or _has_immediate_model_weight(path)


def nested_scan_roots(folder_path: Path) -> list[Path]:
    """Loose GGUFs beside sub-folders are not one model."""
    if _is_model_directory_for_scan(folder_path, entry_limit = _MAX_CUSTOM_FOLDER_ENTRIES):
        return []
    roots: list[Path] = []
    visited = 0
    stack: list[tuple[Path, int]] = [(folder_path, 0)]
    while stack and len(roots) < _MAX_NESTED_SCAN_DIRS:
        current, depth = stack.pop()
        if depth >= _MAX_NESTED_SCAN_DEPTH:
            continue
        children: list[Path] = []
        try:
            with os.scandir(current) as entries:
                for entry in entries:
                    visited += 1
                    if visited > _MAX_NESTED_SCAN_ENTRIES:
                        break
                    name = entry.name
                    if (
                        name.startswith((".", "models--", "datasets--", "spaces--"))
                        or name in _NESTED_SCAN_SKIP_NAMES
                    ):
                        continue
                    try:
                        if not _is_plain_dir_entry(entry):
                            continue
                    except OSError:
                        continue
                    child = Path(entry.path)
                    if not is_loadable_model_dir(child):
                        children.append(child)
        except OSError:
            continue
        children.sort()
        roots.extend(children[: _MAX_NESTED_SCAN_DIRS - len(roots)])
        stack.extend((child, depth + 1) for child in reversed(children))
        if visited > _MAX_NESTED_SCAN_ENTRIES:
            break
    return roots


_SHARD_EVIDENCE_RE = re.compile(r"-\d+-of-\d+\.|\.index\.json$", re.IGNORECASE)
_PAYLOAD_SUFFIXES = (".safetensors", ".gguf", *model_common._LOCAL_CHECKPOINT_EXTENSIONS)


def _payload_evidence(scan_path: Path) -> tuple[bool, bool]:
    weights = quants = False
    for entry in tree_entries(scan_path):
        name = entry.name.lower()
        torn = _SHARD_EVIDENCE_RE.search(name) is not None
        if not torn and not name.endswith(_PAYLOAD_SUFFIXES):
            continue
        try:
            if entry.is_dir():
                continue
            torn = torn or entry.stat().st_size <= 0
        except OSError:
            torn = True
        if torn:
            if name.endswith(".gguf"):
                quants = True
            else:
                weights = True
    return weights, quants


def _weights_complete(scan_path: Path) -> bool:
    # Scan-only: stats miss an index rewritten at equal size and time, and files behind a linked folder.
    return memoized(
        ("weights_complete", os.path.abspath(scan_path)),
        lambda: hf_cache_scan.snapshot_holds_a_complete_payload(scan_path, quants = False)
        or _mlx_has_complete_index_free_shards(scan_path),
    )


def _mlx_has_complete_index_free_shards(path: Path) -> bool:
    from utils.hardware import hardware

    if hardware.DEVICE != hardware.DeviceType.MLX:
        return False
    from core.inference.mlx_memory import mlx_shard_files

    try:
        if (path / "model.safetensors.index.json").exists():
            return False
        config = read_checkpoint_config(path)
        if config is None:
            return False
        families = {}
        for name in mlx_shard_files(os.fspath(path), config):
            shard = Path(name)
            if not shard.is_file() or shard.stat().st_size <= 0:
                return False
            match = hf_cache_scan._WEIGHT_SHARD_RE.search(shard.name)
            if match:
                family = hf_cache_scan._weight_shard_family(path, shard, match)
                families.setdefault(family, set()).add(int(match.group(1)))
        return bool(families) and all(
            hf_cache_scan._shard_family_is_whole(family, indices)
            for family, indices in families.items()
        )
    except (OSError, ValueError):
        return False


def _a_gguf_build_loads(folder: Path) -> bool:
    """Uses the resolver's check so a torn build does not hide a whole one."""
    from hub.utils.gguf import list_local_gguf_variants
    from utils.models.model_config import split_set_is_loadable

    variants, _ = list_local_gguf_variants(str(folder), require_existing_files = True)
    return not variants or any(split_set_is_loadable(folder / v.filename) for v in variants)


def _holds_a_whole_quant_folder(folder: Path) -> bool:
    """A folder keeping each quant in a subfolder lists as unknown, but the resolver loads it."""
    from hub.utils.gguf import list_local_gguf_variants
    from utils.models.model_config import split_set_is_loadable

    try:
        variants, _ = list_local_gguf_variants(str(folder), require_existing_files = True)
    except OSError:
        return False
    return any(split_set_is_loadable(folder / v.filename) for v in variants)


def _apply_payload_partial(scan_path: Path, rows: List[LocalModelInfo]) -> List[LocalModelInfo]:
    """Local folders lack download markers; unknown rows are skipped (diffusers weights sit in subdirs)."""
    if not rows:
        return rows
    if scan_path.is_file():
        # llama-server opens every split part, so a missing or empty one fails the load.
        from utils.models.model_config import split_set_is_loadable
        if split_set_is_loadable(scan_path):
            return rows
        return _apply_format_aware_partial(rows, snapshot_partial = False, gguf_partial = True)
    if not scan_is_dir(scan_path):
        return rows
    judged = {row.model_format for row in rows} - {"unknown"}
    if not judged:
        return rows
    weights, quants = _payload_evidence(scan_path)
    snapshot_partial = weights and bool(judged - {"gguf"}) and not _weights_complete(scan_path)
    gguf_partial = quants and "gguf" in judged and not _a_gguf_build_loads(scan_path)
    if not snapshot_partial and not gguf_partial:
        return rows
    return _apply_format_aware_partial(
        rows, snapshot_partial = snapshot_partial, gguf_partial = gguf_partial
    )


def _resolve_hf_cache_dir() -> Path:
    from utils.hf_cache_settings import get_hf_cache_paths
    return get_hf_cache_paths().hub_cache


def _optional_dirs(label: str, discover) -> tuple[Path, ...]:
    """Returns no roots when discovery fails, so the other sources still scan."""
    try:
        return tuple(discover())
    except Exception as e:
        logger.warning("Skipping %s model folders: %s", label, scrub_paths(e))
        return ()


def _local_inventory_sources() -> _LocalInventorySources:
    from utils.hf_cache_settings import known_hf_hub_caches
    return _LocalInventorySources(
        _resolve_hf_cache_dir(),
        legacy_hf_cache_dir(),
        hf_default_cache_dir(),
        _optional_dirs("LM Studio", lmstudio_model_dirs),
        _optional_dirs("Ollama", ollama_model_dirs),
        _optional_dirs("Hermes", hermes_model_dirs),
        _optional_dirs("known HF cache", known_hf_hub_caches),
        _optional_dirs("oMLX", omlx_model_dirs),
    )


def _scan_models_dir(
    models_dir: Path,
    *,
    limit: int | None = None,
    entry_limit: int | None = None,
) -> List[LocalModelInfo]:
    if not models_dir.exists() or not models_dir.is_dir():
        return []

    _is_self_model = _is_model_directory_for_scan(
        models_dir,
        entry_limit = entry_limit,
    )

    if _is_self_model:
        try:
            updated_at = models_dir.stat().st_mtime
        except OSError:
            updated_at = None
        rows = _classify_local_path(
            models_dir,
            "models_dir",
            updated_at = updated_at,
        )
        return _apply_payload_partial(models_dir, rows)

    found: List[LocalModelInfo] = []
    visited = 0
    try:
        children = models_dir.iterdir()
    except OSError:
        return found
    for child in children:
        if limit is not None and len(found) >= limit:
            break
        visited += 1
        if entry_limit is not None and visited > entry_limit:
            break
        try:
            is_dir = child.is_dir()
            # A loose mmproj, MTP drafter or imatrix is a companion, not a model of its own.
            is_gguf_file = (
                not is_dir
                and _is_main_gguf_filename(child.name)
                and child.is_file()
                and not is_appledouble_metadata(child)
                and not _is_image_lora_file(child)
            )
            if not is_dir and not is_gguf_file:
                continue
            has_model_files = is_gguf_file or _has_immediate_model_signal(child)
        except OSError:
            continue
        if not has_model_files:
            continue
        try:
            updated_at = child.stat().st_mtime
        except OSError:
            updated_at = None
        rows = _classify_local_path(
            child,
            "models_dir",
            updated_at = updated_at,
        )
        rows = _apply_payload_partial(child, rows)
        if limit is not None:
            rows = rows[: max(0, limit - len(found))]
        found.extend(rows)

    if limit is None or len(found) < limit:
        found.extend(
            loose_diffusion_checkpoint_rows(
                models_dir,
                limit = None if limit is None else limit - len(found),
                entry_limit = entry_limit,
            )
        )
    return found


def loose_diffusion_checkpoint_rows(
    folder: Path,
    *,
    limit: int | None = None,
    entry_limit: int | None = None,
) -> List[LocalModelInfo]:
    from hub.utils.comfy_models import loose_diffusion_checkpoints

    rows: List[LocalModelInfo] = []
    for path in loose_diffusion_checkpoints(folder, entry_limit = entry_limit, unsupported = True):
        if limit is not None and len(rows) >= limit:
            break
        try:
            stat_result = path.stat()
        except OSError:
            continue
        rows.append(
            model_common._local_model_info(
                scan_path = path,
                load_path = path,
                source = "models_dir",
                model_format = "unknown",
                artifact_kind = "single_file_checkpoint",
                updated_at = stat_result.st_mtime,
                size_bytes = stat_result.st_size,
            )
        )
    return rows


def _an_older_snapshot_holds_a_gguf(path: Path) -> bool:
    """A newer snapshot with only a drafter or mmproj must not hide an older whole GGUF."""
    repo_dir = path.parent.parent if path.parent.name == "snapshots" else path
    try:
        snapshots = [
            entry.path for entry in folder_entries(repo_dir / "snapshots") if entry.is_dir()
        ]
    except OSError:
        return False
    return any(
        model_common._main_gguf_files(snapshot)
        or any(
            gguf.is_file()
            for gguf in model_common._quant_folder_gguf_files(
                snapshot, model_common._iter_hf_cache_model_files(snapshot)
            )
        )
        for snapshot in snapshots
    )


_NUMBERED_SHARD = re.compile(r"-\d{5}-of-\d{5}\.safetensors$", re.IGNORECASE)


def _is_single_checkpoint_dir(path: Path) -> bool:
    from core.inference.diffusion_local_files import resolve_local_single_file

    name = resolve_local_single_file(str(path))
    if not name or _NUMBERED_SHARD.search(name):
        return False
    try:
        return (path / name).stat().st_size > 0 and not _is_image_lora_file(path / name)
    except OSError:
        return False


def _is_loose_diffusion_checkpoint_row(model: LocalModelInfo) -> bool:
    return model.artifact_kind == "single_file_checkpoint" and model.path.lower().endswith(
        ".safetensors"
    )


def _safe_is_dir(path: Path) -> bool:
    """An unreadable path counts as not a directory, so the Hub page does not 500."""
    try:
        return path.is_dir()
    except OSError:
        return False


def _hf_repo_dir_has_content(repo_dir: Path) -> bool:
    blobs_dir = repo_dir / "blobs"
    try:
        if any(entry.is_file() or entry.is_symlink() for entry in folder_entries(blobs_dir)):
            return True
    except OSError:
        pass
    return _hf_snapshots_hold_files(repo_dir)


def _hf_snapshots_hold_files(repo_dir: Path) -> bool:
    """Without symlinks, huggingface_hub leaves blobs/ empty, so real files live in snapshots/."""
    snapshot = hf_cache_scan.latest_snapshot_dir(repo_dir)
    if snapshot is None:
        return False
    walked = 0
    snapshots = repo_dir / "snapshots"
    pending = [snapshots, snapshot]
    while pending:
        try:
            entries = os.scandir(pending.pop())
        except OSError:
            continue
        with entries:
            listing = iter(entries)
            while True:
                try:
                    entry = next(listing)
                except StopIteration:
                    break
                except OSError:
                    break
                walked += 1
                if walked > model_common._HF_CACHE_MODEL_FILE_PROBE_LIMIT:
                    return False
                try:
                    if entry.is_dir(follow_symlinks = False):
                        directory = Path(entry.path)
                        if directory != snapshot:
                            pending.append(directory)
                    elif (
                        Path(entry.path).parent != snapshots
                        and entry.is_file()
                        and entry.name not in hf_cache_scan._CACHE_ENTRIES_TO_IGNORE
                        and not is_appledouble_metadata(Path(entry.path))
                    ):
                        return True
                except OSError:
                    continue
    return False


def _discover_hf_cache(
    cache_dir: Path, *, entry_limit: int | None = None
) -> list[tuple[Path, str, Optional[float]]]:
    if not _safe_is_dir(cache_dir):
        return []

    discovered: List[tuple[Path, str, Optional[float]]] = []
    visited = 0
    try:
        entries = cache_dir.iterdir()
    except OSError:
        return []
    for repo_dir in entries:
        visited += 1
        if entry_limit is not None and visited > entry_limit:
            break
        if not repo_dir.name.startswith("models--"):
            continue
        if not repo_dir.is_dir():
            continue
        if not _hf_repo_dir_has_content(repo_dir):
            continue
        repo_name = repo_dir.name[len("models--") :]
        if not repo_name:
            continue
        model_id = repo_name.replace("--", "/")
        try:
            updated_at = repo_dir.stat().st_mtime
        except OSError:
            updated_at = None
        discovered.append((repo_dir, model_id, updated_at))
    return discovered


_HF_METADATA_ONLY_FILENAMES = frozenset(
    {
        "README.md",
        "added_tokens.json",
        "chat_template.jinja",
        "chat_template.json",
        "config.json",
        "feature_extractor_config.json",
        "generation_config.json",
        "merges.txt",
        "model_index.json",
        "modular_model_index.json",
        "modules.json",
        "params.json",
        "preprocessor_config.json",
        "processor_config.json",
        "sentencepiece.bpe.model",
        "special_tokens_map.json",
        "spiece.model",
        "tekken.json",
        "tokenizer.json",
        "tokenizer.model",
        "tokenizer_config.json",
        "video_preprocessor_config.json",
        "vocab.json",
        "vocab.txt",
    }
)


def _hf_cache_contains_only_metadata(repo_dir: Path) -> bool:
    """Unknown or unreadable entries stay visible."""
    if hf_cache_scan._repo_has_a_dangling_ref(repo_dir):
        return False
    pending = [repo_dir / "snapshots"]
    seen = 0
    linked: set[str] = set()
    try:
        while pending:
            with os.scandir(pending.pop()) as entries:
                for entry in entries:
                    seen += 1
                    if seen > model_common._HF_CACHE_MODEL_FILE_PROBE_LIMIT:
                        return False
                    if entry.name in hf_cache_scan._CACHE_ENTRIES_TO_IGNORE or (
                        is_appledouble_metadata(Path(entry.path))
                    ):
                        continue
                    if entry.is_dir(follow_symlinks = False):
                        pending.append(Path(entry.path))
                    elif (
                        entry.name in _HF_METADATA_ONLY_FILENAMES
                        and entry.is_file()
                        and entry.stat().st_size > 0
                    ):
                        linked.add(os.path.realpath(entry.path))
                    else:
                        return False
        # A blob no snapshot links to may be weights.
        blobs = repo_dir / "blobs"
        if blobs.is_dir():
            with os.scandir(blobs) as entries:
                for entry in entries:
                    seen += 1
                    if seen > model_common._HF_CACHE_MODEL_FILE_PROBE_LIMIT:
                        return False
                    if os.path.realpath(entry.path) not in linked:
                        return False
    except OSError:
        return False
    return bool(linked)


def _scan_hf_cache(
    cache_dir: Path,
    *,
    entry_limit: int | None = None,
    active_cache: bool = True,
    discovered: Optional[list[tuple[Path, str, Optional[float]]]] = None,
    variant_states: Optional[download_manifest.VariantStateIndex] = None,
    active_hub_cache: Optional[Path] = None,
) -> List[LocalModelInfo]:
    if discovered is None:
        discovered = _discover_hf_cache(cache_dir, entry_limit = entry_limit)
    if not discovered:
        return []
    if variant_states is None:
        # The caller's guarded build already failed; an unguarded retry would raise again.
        try:
            variant_states = download_manifest.build_variant_state_index(
                [("model", model_id, cache_dir) for _repo, model_id, _updated in discovered],
                active_hub_cache = active_hub_cache
                or (cache_dir if active_cache else _resolve_hf_cache_dir()),
            )
        except Exception as e:
            logger.warning(
                "Could not build Hub-state index for %s: %s",
                short_path_for_log(cache_dir),
                scrub_paths(e),
            )
            variant_states = None

    found: list[LocalModelInfo] = []
    for repo_dir, model_id, updated_at in discovered:
        variant_state = (
            variant_states.for_repo("model", model_id, hub_cache = cache_dir)
            if variant_states is not None
            else None
        )
        snapshot_partial, gguf_partial = hf_cache_scan.repo_partial_verdicts(
            model_id, repo_dir, variant_state = variant_state
        )
        has_gguf_variant_state, gguf_variant_state_size = _gguf_variant_state_summary(
            model_id,
            hub_cache = cache_dir,
            variant_state = variant_state,
        )
        snapshot_partial_transport = (
            hf_cache_scan.partial_transport_for(
                "model",
                model_id,
                repo_cache_dir = repo_dir,
            )
            if snapshot_partial
            else None
        )
        snapshot_partial_resumable = snapshot_partial and hf_cache_scan.partial_resume_available(
            "model",
            model_id,
            repo_cache_dir = repo_dir,
        )
        from hub.utils.mlx_variants import stranded_root_snapshot

        # A precision-folder download moved refs/main off the root checkpoint a bare id still loads.
        if stranded := stranded_root_snapshot(model_id, repo_dir):
            snapshot_partial, snapshot_partial_transport, snapshot_partial_resumable = (
                False,
                None,
                False,
            )
        newest = hf_cache_scan.resolve_hf_cache_realpath(repo_dir)
        if stranded:
            resolved = str(scan_resolve(stranded))
        elif newest:
            resolved = str(hf_cache_scan.main_or_newest_checkpoint(repo_dir, Path(newest)))
        else:
            resolved = None
        scan_path = Path(resolved) if resolved else repo_dir
        kept = (
            hf_cache_scan.kept_copy_snapshot(model_id, repo_dir, scan_path, variant_state)
            if resolved and not stranded
            else None
        )
        for candidate in filter(None, (scan_path, kept)):
            candidate_load_path = repo_dir if active_cache else candidate
            rows = _classify_local_path(
                candidate,
                "hf_cache",
                load_path = candidate_load_path,
                display_name = model_id.split("/")[-1],
                model_id = model_id,
                updated_at = updated_at,
                partial = False,
                active_cache = active_cache,
            )
            scan_path, load_path = candidate, candidate_load_path
            # Other weights in the newest snapshot keep their row.
            if any(row.model_format not in ("gguf", "unknown") for row in rows):
                break
        # Model pickers can cache configs and module lists before any download starts.
        if (
            len(rows) == 1
            and rows[0].partial
            and not snapshot_partial
            and not gguf_partial
            and not has_gguf_variant_state
            and _hf_cache_contains_only_metadata(repo_dir)
            and not (active_cache and _prequant_stands_in(model_id, scan_path))
        ):
            continue
        if not rows:
            if has_gguf_variant_state and gguf_partial:
                rows = [
                    _local_model_info(
                        scan_path = repo_dir,
                        load_path = load_path,
                        source = "hf_cache",
                        model_format = "gguf",
                        display_name = model_id.split("/")[-1],
                        model_id = model_id,
                        updated_at = updated_at,
                        partial = True,
                        requires_variant = True,
                        size_bytes = gguf_variant_state_size,
                        active_cache = active_cache,
                    )
                ]
            else:
                rows = [
                    _local_model_info(
                        scan_path = repo_dir,
                        load_path = load_path,
                        source = "hf_cache",
                        model_format = "unknown",
                        display_name = model_id.split("/")[-1],
                        model_id = model_id,
                        updated_at = updated_at,
                        partial = snapshot_partial or gguf_partial,
                        active_cache = active_cache,
                    )
                ]
        elif (
            has_gguf_variant_state
            and gguf_partial
            and not any(row.model_format == "gguf" for row in rows)
        ):
            rows.append(
                _local_model_info(
                    scan_path = repo_dir,
                    load_path = load_path,
                    source = "hf_cache",
                    model_format = "gguf",
                    display_name = model_id.split("/")[-1],
                    model_id = model_id,
                    updated_at = updated_at,
                    partial = True,
                    requires_variant = True,
                    size_bytes = gguf_variant_state_size,
                    active_cache = active_cache,
                )
            )
        rows = _apply_format_aware_partial(
            rows,
            snapshot_partial = snapshot_partial,
            gguf_partial = gguf_partial,
            snapshot_partial_transport = snapshot_partial_transport,
            snapshot_partial_resumable = snapshot_partial_resumable,
        )
        rows = _precision_folder_rows(model_id, repo_dir, rows)
        gguf_quants = (
            frozenset(map(str.lower, hf_cache_scan.complete_snapshot_variants(str(scan_path))))
            if any(row.model_format == "gguf" for row in rows)
            else frozenset()
        )
        for row in rows:
            row._scan_gguf_quants = gguf_quants
            row._scan_unfinished = snapshot_partial or gguf_partial
            row._scan_gguf_unfinished = gguf_partial and has_gguf_variant_state
        # Denoiser-less pipeline: partial so no picker loads it, flagged so the Hub offers no Continue.
        latest_snapshot = hf_cache_scan.latest_snapshot_dir(repo_dir)
        no_denoiser = not snapshot_partial and hf_cache_scan.snapshot_pipeline_missing_denoiser(
            latest_snapshot
        )
        # A cached FP8/INT8 denoiser serves only loads by repo id, which needs the active cache.
        denoiser_absent = no_denoiser and not (
            active_cache and _prequant_stands_in(model_id, latest_snapshot)
        )
        if no_denoiser and not denoiser_absent:
            rows = [
                row.model_copy(
                    update = {
                        "model_format": "safetensors",
                        "runtime": model_common._runtime_for_format("safetensors"),
                        "inventory_id": _local_inventory_id(row.source, "safetensors", model_id),
                        "partial": False,
                    }
                )
                if row.model_format == "unknown"
                else row
                for row in rows
            ]
        if not snapshot_partial and (
            denoiser_absent
            or hf_cache_scan.snapshot_is_encoder_companion(model_id, repo_dir, latest_snapshot)
        ):
            # Some denoiser shards on disk means a torn download: partial, but not flagged.
            companion_prefetch = not hf_cache_scan.snapshot_denoiser_has_weights(latest_snapshot)
            rows = [
                row
                if row.model_format == "gguf"
                else row.model_copy(update = {"companion_prefetch": companion_prefetch})
                for row in _apply_format_aware_partial(
                    rows, snapshot_partial = True, gguf_partial = gguf_partial
                )
            ]
        rows = _artifact_mirror_rows(
            model_id,
            repo_dir,
            rows,
            load_path = load_path,
            updated_at = updated_at,
            active_cache = active_cache,
        )
        if not snapshot_partial and not gguf_partial:
            for row in rows:
                row._scan_holds_parts = row.companion_prefetch or (
                    row.partial and row.model_format == "unknown"
                )
        found.extend(rows)
    return found


def _precision_folder_rows(
    model_id: str, repo_dir: Path, rows: List[LocalModelInfo]
) -> List[LocalModelInfo]:
    """MLX precision-folder repos load through a folder: complete while one loads, but not trainable."""
    from hub.utils.mlx_variants import folder_only_precision_folders, preferred_precision_folder

    folders = folder_only_precision_folders(model_id, repo_dir)
    if folders is None:
        return rows
    folder = folders.get(preferred_precision_folder(folders))
    partial = folder is None
    chat = not partial and model_common._local_transformers_can_chat(folder) is not False
    return [
        row
        if row.model_format == "gguf"
        else row.model_copy(
            update = {
                "model_format": "safetensors",
                "runtime": model_common._runtime_for_format("safetensors"),
                "artifact_kind": "transformers_model",
                "inventory_id": _local_inventory_id(row.source, "safetensors", model_id),
                "partial": partial,
                # Another cache's copy loads by path: the folder's, not the snapshot root's.
                **({"load_id": str(folder)} if folder and row.active_cache is False else {}),
                "capabilities": _capabilities_for_format(
                    "safetensors", row.source, partial = partial
                ).model_copy(
                    update = {
                        "can_chat": chat,
                        "requires_variant": not partial,
                        "can_train": False,
                        "supports_lora": False,
                        "train_block_reason": model_common.PRECISION_FOLDERS_TRAIN_BLOCK_REASON,
                    }
                ),
            }
        )
        for row in rows
    ]


def _hosts_artifacts(repo_id: str) -> bool:
    try:
        from core.inference.diffusion_families import mirror_hosts_artifacts
        return mirror_hosts_artifacts(repo_id)
    except Exception:  # noqa: BLE001 -- no table means no artifact mirrors
        return False


def _cached_gguf_bytes(repo_dir: Path) -> int:
    seen: dict[str, int] = {}
    try:
        for path in (repo_dir / "snapshots").rglob("*.gguf"):
            if path.is_file():
                seen[str(path.resolve())] = path.stat().st_size
    except OSError:
        pass
    return sum(seen.values())


def _artifact_mirror_rows(
    model_id: str,
    repo_dir: Path,
    rows: List[LocalModelInfo],
    *,
    load_path: Optional[Path] = None,
    updated_at: Optional[float] = None,
    active_cache: bool = True,
) -> List[LocalModelInfo]:
    """Artifact mirror base folders never form a pipeline row, since deletes are whole-repo or per-quant."""
    if not _hosts_artifacts(model_id):
        return rows
    snapshot = hf_cache_scan.latest_snapshot_dir(repo_dir)
    if snapshot is None or not hf_cache_scan.snapshot_has_pipeline_index(snapshot):
        return rows
    gguf_rows = [row for row in rows if row.model_format == "gguf"]
    if not gguf_rows and (gguf_bytes := _cached_gguf_bytes(repo_dir)):
        # Quants may sit in an older revision than the newest snapshot; recover their GGUF row.
        gguf_rows = [
            _local_model_info(
                scan_path = repo_dir,
                load_path = load_path or repo_dir,
                source = "hf_cache",
                model_format = "gguf",
                display_name = model_id.split("/")[-1],
                model_id = model_id,
                updated_at = updated_at,
                partial = False,
                requires_variant = True,
                size_bytes = gguf_bytes,
                active_cache = active_cache,
            )
        ]
    if gguf_rows:
        from hub.services.models.cache_inventory import artifact_folder_bytes
        folder_bytes = artifact_folder_bytes(repo_dir)
        return [
            row.model_copy(update = {"size_bytes": int(row.size_bytes or 0) + folder_bytes})
            for row in gguf_rows
        ]
    return [row.model_copy(update = {"partial": True, "companion_prefetch": True}) for row in rows]


def _merge_artifact_mirror_roots(
    rows_by_root: list[tuple[Path, List[LocalModelInfo]]],
) -> List[LocalModelInfo]:
    """Each cache root keeps its own row since deletes are root-scoped."""
    gguf_ids = {
        (row.model_id or "").lower()
        for _root, rows in rows_by_root
        for row in rows
        if row.model_format == "gguf" and row.model_id and _hosts_artifacts(row.model_id)
    }
    out: List[LocalModelInfo] = []
    for _root, rows in rows_by_root:
        for row in rows:
            if row.model_format != "gguf" and (row.model_id or "").lower() in gguf_ids:
                row = row.model_copy(update = {"partial": True, "companion_prefetch": True})
            out.append(row)
    return out


def _scan_lmstudio_dir(
    lm_dir: Path,
    *,
    entry_limit: int | None = None,
    source: LocalModelSource = "lmstudio",
) -> List[LocalModelInfo]:
    if not lm_dir.exists() or not lm_dir.is_dir():
        return []

    if _is_model_directory(lm_dir) or _is_diffusers_pipeline_dir(lm_dir):
        try:
            updated_at = lm_dir.stat().st_mtime
        except OSError:
            updated_at = None
        rows = _classify_local_path(
            lm_dir,
            source,
            updated_at = updated_at,
        )
        return _apply_payload_partial(lm_dir, rows)

    found: List[LocalModelInfo] = []
    visited = 0
    exhausted = False

    def _consume_visit() -> bool:
        nonlocal visited
        visited += 1
        return entry_limit is not None and visited > entry_limit

    try:
        children = lm_dir.iterdir()
    except OSError:
        return found
    for child in children:
        if _consume_visit():
            break
        try:
            if not child.is_dir():
                if (
                    _is_main_gguf_filename(child.name)
                    and child.is_file()
                    and not is_appledouble_metadata(child)
                    and not _is_image_lora_file(child)
                ):
                    try:
                        updated_at = child.stat().st_mtime
                    except OSError:
                        updated_at = None
                    rows = _classify_local_path(
                        child,
                        source,
                        updated_at = updated_at,
                    )
                    found.extend(_apply_payload_partial(child, rows))
                continue

            # A diffusers pipeline counts as a model, or its component subdirs are walked as models.
            if _is_model_directory(child) or _is_diffusers_pipeline_dir(child):
                try:
                    updated_at = child.stat().st_mtime
                except OSError:
                    updated_at = None
                rows = _classify_local_path(
                    child,
                    source,
                    updated_at = updated_at,
                )
                found.extend(_apply_payload_partial(child, rows))
                continue

            for model_dir in child.iterdir():
                if _consume_visit():
                    exhausted = True
                    break
                try:
                    if model_dir.is_dir():
                        has_model = _has_immediate_model_signal(model_dir)
                        if not has_model:
                            continue
                        model_id = f"{child.name}/{model_dir.name}"
                        try:
                            updated_at = model_dir.stat().st_mtime
                        except OSError:
                            updated_at = None
                        rows = _classify_local_path(
                            model_dir,
                            source,
                            display_name = model_dir.name,
                            model_id = model_id,
                            updated_at = updated_at,
                        )
                        found.extend(_apply_payload_partial(model_dir, rows))
                    elif (
                        _is_main_gguf_filename(model_dir.name)
                        and model_dir.is_file()
                        and not is_appledouble_metadata(model_dir)
                        and not _is_image_lora_file(model_dir)
                    ):
                        try:
                            updated_at = model_dir.stat().st_mtime
                        except OSError:
                            updated_at = None
                        rows = _classify_local_path(
                            model_dir,
                            source,
                            model_id = f"{child.name}/{model_dir.stem}",
                            updated_at = updated_at,
                        )
                        found.extend(_apply_payload_partial(model_dir, rows))
                except OSError:
                    continue
            if exhausted:
                break
        except OSError:
            continue
    return found


def _resolve_allowed_models_dir(models_dir: str, allowed_roots: list[Path]) -> Path:
    if not models_dir or not models_dir.strip():
        raise ValueError("Directory not allowed")

    if share_outside_account(models_dir, *allowed_roots):
        raise ValueError("Directory not allowed")
    requested = Path(os.path.realpath(os.path.expanduser(normalize_path(models_dir.strip()))))
    if any(path_is_same_or_child(requested, root) for root in allowed_roots):
        return requested

    raise ValueError("Directory not allowed")


def _inventory_path_identity(raw_path: str) -> str:
    raw = raw_path.strip()
    if share_outside_account(raw):
        return os.path.normcase(raw)
    try:
        normalized = normalize_path(raw)
        return os.path.normcase(os.path.realpath(os.path.expanduser(normalized)))
    except (OSError, UnicodeError, ValueError):
        # Keep malformed sources distinct until the worker turns them into a 403 or a skip.
        return os.path.normcase(raw)


def _inventory_physical_identity(raw_path: str) -> str:
    return gguf.local_path_physical_identity(raw_path)


_IO_REPARSE_TAG_MOUNT_POINT = getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", 0xA0000003)


def _is_link_component(path: Path) -> bool:
    # is_symlink() is False for a Windows junction (mklink /J needs no admin), so read the reparse tag too.
    try:
        st = os.lstat(path)
    except OSError:
        return False
    return stat.S_ISLNK(st.st_mode) or (
        getattr(st, "st_reparse_tag", 0) == _IO_REPARSE_TAG_MOUNT_POINT
    )


def _local_model_path_is_symlink(raw_path: str) -> bool:
    path = Path(raw_path)
    return any(_is_link_component(p) for p in (path, *path.parents))


def _prefer_local_inventory_row(candidate: LocalModelInfo, existing: LocalModelInfo) -> bool:
    if candidate.partial != existing.partial:
        return not candidate.partial
    if (candidate.active_cache is True) != (existing.active_cache is True):
        return candidate.active_cache is True
    candidate_link = _local_model_path_is_symlink(candidate.path)
    existing_link = _local_model_path_is_symlink(existing.path)
    if candidate_link != existing_link:
        return not candidate_link
    return _prefer_complete_larger(
        candidate.partial,
        candidate.size_bytes,
        existing.partial,
        existing.size_bytes,
    )


def _custom_alias_key(model: LocalModelInfo) -> str:
    # Resolve only the scan root, so links below it stay separate aliases.
    root = model._scan_root
    if not root:
        return model.path
    try:
        return os.path.join(os.path.realpath(root), os.path.relpath(model.path, root))
    except (OSError, ValueError):
        return model.path


def _dedupe_custom_local_models(custom_models: List[LocalModelInfo]) -> list[LocalModelInfo]:
    """Symlink aliases of one model stay separate rows to keep their own settings (#10605)."""
    by_physical: dict[tuple[str, str], list[LocalModelInfo]] = {}
    for model in custom_models:
        physical = _inventory_physical_identity(model.path)
        by_physical.setdefault((physical, model.model_format), []).append(model)

    kept: list[LocalModelInfo] = []
    for group in by_physical.values():
        by_alias_path: dict[str, list[LocalModelInfo]] = {}
        for model in group:
            by_alias_path.setdefault(_custom_alias_key(model), []).append(model)
        unique_rows: list[LocalModelInfo] = []
        for alias_group in by_alias_path.values():
            winner = alias_group[0]
            for candidate in alias_group[1:]:
                if _prefer_local_inventory_row(candidate, winner):
                    winner = candidate
            unique_rows.append(winner)

        symlinks = [m for m in unique_rows if _local_model_path_is_symlink(m.path)]
        non_symlinks = [m for m in unique_rows if not _local_model_path_is_symlink(m.path)]
        if len(symlinks) >= 2 and not non_symlinks:
            kept.extend(unique_rows)
            continue
        winner = unique_rows[0]
        for candidate in unique_rows[1:]:
            if _prefer_local_inventory_row(candidate, winner):
                winner = candidate
        kept.append(winner)
    return kept


def _coerce_scan_folder_path(raw_path: str) -> str:
    """The registry stores directories, so a weight-file path is reduced to its parent."""
    if not raw_path or not raw_path.strip():
        raise ValueError("Path cannot be empty")
    raw = raw_path.strip()
    if "\x00" in raw:
        raise ValueError("Path cannot contain null bytes")

    def normalize(value: str) -> Path:
        return Path(os.path.realpath(os.path.expanduser(normalize_path(value))))

    try:
        normalized = normalize(raw)
    except (OSError, ValueError) as e:
        raise ValueError(f"Path is not readable: {e}") from e
    try:
        exists = normalized.exists()
        is_dir = normalized.is_dir()
        is_file = normalized.is_file()
    except (OSError, ValueError) as e:
        raise ValueError(f"Path is not readable: {e}") from e

    if not exists and "\\" in raw:
        try:
            slash_normalized = normalize(raw.replace("\\", "/"))
            slash_exists = slash_normalized.exists()
        except (OSError, ValueError) as e:
            raise ValueError(f"Path is not readable: {e}") from e
        if slash_exists:
            normalized = slash_normalized
            try:
                is_dir = normalized.is_dir()
                is_file = normalized.is_file()
            except (OSError, ValueError) as e:
                raise ValueError(f"Path is not readable: {e}") from e
            exists = True

    if not exists:
        return str(normalized)
    if is_dir:
        return str(normalized)
    if is_file:
        suffix = normalized.suffix.lower()
        if suffix not in {".gguf", ".safetensors", ".bin"}:
            raise ValueError("Path must be a folder or model weight file")
        return str(normalized.parent)
    return str(normalized)


def _scan_source(label: str, scanner, path: Path) -> List[LocalModelInfo]:
    try:
        return scanner(path)
    except Exception as e:
        logger.warning(
            "Skipping %s scan for %s: %s", label, short_path_for_log(path), scrub_paths(e)
        )
        return []


_CUSTOM_FOLDER_SCAN_TIMEOUT_ENV = "UNSLOTH_STUDIO_CUSTOM_FOLDER_SCAN_TIMEOUT_S"
_CUSTOM_FOLDER_SCAN_TIMEOUT_DEFAULT_S = 10.0
# Hub aborts /api/hub/local at 30s; all waits in one listing, retries included, share this time budget.
_CUSTOM_FOLDER_SCAN_TIMEOUT_MAX_S = 20.0
_CUSTOM_FOLDER_SCAN_FLOOR_S = 1.0
_listing_deadline: contextvars.ContextVar[Optional[float]] = contextvars.ContextVar(
    "custom_folder_listing_deadline", default = None
)


def _custom_folder_scan_timeout_s() -> float:
    raw = os.environ.get(_CUSTOM_FOLDER_SCAN_TIMEOUT_ENV, "")
    if not raw.strip():
        return _CUSTOM_FOLDER_SCAN_TIMEOUT_DEFAULT_S
    try:
        value = float(raw)
    except ValueError:
        value = math.nan
    if not math.isfinite(value):
        logger.warning(
            "Ignoring %s=%r: not a number of seconds", _CUSTOM_FOLDER_SCAN_TIMEOUT_ENV, raw
        )
        return _CUSTOM_FOLDER_SCAN_TIMEOUT_DEFAULT_S
    clamped = min(max(value, 1.0), _CUSTOM_FOLDER_SCAN_TIMEOUT_MAX_S)
    if clamped != value:
        logger.warning(
            "%s=%s is outside 1-%.0fs; using %.0fs",
            _CUSTOM_FOLDER_SCAN_TIMEOUT_ENV,
            raw,
            _CUSTOM_FOLDER_SCAN_TIMEOUT_MAX_S,
            clamped,
        )
    return clamped


# A thread per scan: a fixed pool lets a few hung mounts starve healthy folders.
_CUSTOM_FOLDER_SCAN_TIMEOUT_S = _custom_folder_scan_timeout_s()
_custom_folder_scans: dict[str, tuple[float, concurrent.futures.Future]] = {}
_custom_folder_scans_lock = threading.Lock()


def _run_into(future: concurrent.futures.Future, context: contextvars.Context, work) -> None:
    if not future.set_running_or_notify_cancel():
        return
    try:
        result = context.run(work)
    except BaseException as e:  # noqa: BLE001 -- handed to the waiter
        future.set_exception(e)
    else:
        future.set_result(result)


def _submit_custom_folder_scan(row_path: str, work) -> Optional[concurrent.futures.Future]:
    """None while an earlier scan is stuck past budget, keeping stuck threads to one per folder."""
    with _custom_folder_scans_lock:
        started, running = _custom_folder_scans.get(row_path, (0.0, None))
        if (
            running is not None
            and not running.done()
            and time.monotonic() - started > _CUSTOM_FOLDER_SCAN_TIMEOUT_S
        ):
            return None
        future: concurrent.futures.Future = concurrent.futures.Future()
        threading.Thread(
            target = _run_into,
            args = (future, contextvars.copy_context(), work),
            name = "scan-folder",
            daemon = True,
        ).start()
        # Keep the oldest running scan: replacing it would restart the clock on a hung mount.
        if running is None or running.done():
            _custom_folder_scans[row_path] = (time.monotonic(), future)
        return future


def _abandon_custom_folder_scan(
    row_path: str, future: concurrent.futures.Future, waited: float
) -> None:
    logger.warning(
        "Scan folder %s took over %.0fs; skipped this listing",
        short_path_for_log(row_path),
        waited,
    )
    with _custom_folder_scans_lock:
        # Cut short by the shared deadline: mark past budget, or the next listing rescans the hung mount.
        if _custom_folder_scans.get(row_path, (0.0, None))[1] is future:
            _custom_folder_scans[row_path] = (-math.inf, future)
    record_scan_slow(row_path)
    future.add_done_callback(lambda _f: clear_scan_slow(row_path))


def run_custom_folder_bounded_sync(
    row_path: str,
    work,
    deadline: Optional[float] = None,
):
    """Blocks, so call it off the event loop; None means skipped for being slow."""
    future = _submit_custom_folder_scan(row_path, work)
    if future is None:
        return None
    timeout = _CUSTOM_FOLDER_SCAN_TIMEOUT_S
    if deadline is None:
        deadline = _listing_deadline.get()
    if deadline is not None:
        timeout = min(timeout, max(deadline - time.monotonic(), _CUSTOM_FOLDER_SCAN_FLOOR_S))
    try:
        return future.result(timeout = timeout)
    except concurrent.futures.TimeoutError:
        _abandon_custom_folder_scan(row_path, future, timeout)
        return None


def _discover_custom_folder_hf_caches(folder_path: Path) -> list[tuple[Path, Optional[list]]]:
    try:
        cache_dirs = hf_cache_scan.scan_folder_hf_caches(folder_path)
    except Exception as e:
        logger.warning(
            "Skipping HF caches under %s: %s", short_path_for_log(folder_path), scrub_paths(e)
        )
        return []
    hf_caches = []
    for cache_dir in cache_dirs:
        try:
            discovered = _discover_hf_cache(cache_dir, entry_limit = _MAX_CUSTOM_FOLDER_ENTRIES)
        except Exception as e:
            logger.warning(
                "Skipping custom HF cache scan for %s: %s",
                short_path_for_log(cache_dir),
                scrub_paths(e),
            )
            discovered = []
        hf_caches.append((cache_dir, discovered))
    return hf_caches


def _collect_models_from_default_sources(
    models_root: Path,
    sources: _LocalInventorySources,
    custom_folders: list[dict],
    *,
    materialize_ollama_links: bool = False,
) -> List[LocalModelInfo]:
    """Blocks, so call off the event loop; rows are not yet hidden-filtered or deduped."""
    (
        hf_cache_dir,
        legacy_hf,
        hf_default,
        lm_dirs,
        ollama_dirs,
        hermes_dirs,
        known_hf_caches,
        omlx_dirs,
    ) = sources
    # LM Studio and oMLX list the files of their own folder; splitting it here would list them twice.
    root_identity = _inventory_physical_identity(str(models_root))
    native = {_inventory_physical_identity(str(d)) for d in (*lm_dirs, *omlx_dirs)}
    local_models = _scan_source(
        "models directory",
        _scan_models_dir if root_identity in native else _scan_plain_models_dir,
        models_root,
    )
    hf_sources = []
    seen_hf: set[str] = set()
    for label, cache_dir, active in (
        ("HF cache", hf_cache_dir, True),
        *(
            (label, path, False)
            for label, path in (("legacy HF cache", legacy_hf), ("default HF cache", hf_default))
            if _safe_is_dir(path)
        ),
        *(("previous HF cache", path, False) for path in known_hf_caches),
        *(("oMLX HF cache", path, False) for path in omlx_dirs),
    ):
        try:
            key = os.path.normcase(str(cache_dir.resolve(strict = False)))
        except (OSError, RuntimeError) as exc:
            logger.warning("Skipping %s model folders: %s", label, scrub_paths(exc))
            continue
        if key in seen_hf:
            continue
        seen_hf.add(key)
        hf_sources.append((label, cache_dir, active))

    discovered_sources = []
    custom_sources = []
    state_repositories = []
    for label, cache_dir, active_cache in hf_sources:
        discovered = _scan_source(label, _discover_hf_cache, cache_dir)
        discovered_sources.append((label, cache_dir, active_cache, discovered))
        state_repositories.extend(
            ("model", model_id, cache_dir) for _repo, model_id, _updated in discovered
        )
    custom_deadline = (
        _listing_deadline.get() or time.monotonic() + _CUSTOM_FOLDER_SCAN_TIMEOUT_MAX_S
    )
    for folder in custom_folders:
        folder_path = Path(normalize_path(folder["path"])).expanduser()
        # The status registry is keyed on the registered path, not the normalized Path.
        row_path = str(folder["path"])
        hf_caches = run_custom_folder_bounded_sync(
            row_path,
            lambda path = folder_path: _discover_custom_folder_hf_caches(path),
            custom_deadline,
        )
        if hf_caches is None:
            continue
        for cache_dir, discovered in hf_caches:
            state_repositories.extend(
                ("model", model_id, cache_dir) for _repo, model_id, _updated in discovered
            )
        custom_sources.append((folder_path, hf_caches, row_path, bool(folder.get("recursive"))))
    try:
        # Taken before the index reads the Hub state, so a write in between misses next time.
        partial_verdict_cache.scan_token()
        variant_states = download_manifest.build_variant_state_index(
            state_repositories,
            active_hub_cache = hf_cache_dir,
        )
    except Exception as e:
        logger.warning("Could not build shared Hub-state index: %s", scrub_paths(e))
        variant_states = None
    hf_rows_by_root: list[tuple[Path, List[LocalModelInfo]]] = []
    for label, cache_dir, active_cache, discovered in discovered_sources:
        hf_rows_by_root.append(
            (
                cache_dir,
                _scan_source(
                    label,
                    lambda path, rows = discovered, active = active_cache: _scan_hf_cache(
                        path,
                        active_cache = active,
                        discovered = rows,
                        variant_states = variant_states,
                        active_hub_cache = hf_cache_dir,
                    ),
                    cache_dir,
                ),
            )
        )
    local_models += _merge_artifact_mirror_roots(hf_rows_by_root)

    for lm_dir in lm_dirs:
        local_models += _scan_source("LM Studio", _scan_lmstudio_dir, lm_dir)

    for omlx_dir in omlx_dirs:
        local_models += _scan_source(
            "oMLX",
            lambda path: _scan_lmstudio_dir(path, source = "omlx"),
            omlx_dir,
        )

    for ollama_dir in ollama_dirs:
        local_models += _scan_source(
            "Ollama",
            lambda path: scan_ollama_dir(path, materialize_links = materialize_ollama_links),
            ollama_dir,
        )

    for hermes_dir in hermes_dirs:
        local_models += _scan_source("Hermes", scan_hermes_dir, hermes_dir)

    hermes_identities = {_inventory_physical_identity(str(d)) for d in hermes_dirs}
    listed_natively = frozenset(
        _inventory_physical_identity(row.path)
        for row in (local_models if custom_sources else ())
        if row.model_format == "gguf" and row.source in ("models_dir", "lmstudio", "omlx")
    )

    def scan_folder(folder_path: Path, hf_caches, recursive: bool) -> List[LocalModelInfo]:
        nested_roots = tuple(nested_scan_roots(folder_path)) if recursive else ()
        custom_models = _scan_custom_folder(
            folder_path,
            hf_caches = hf_caches,
            variant_states = variant_states,
            active_hub_cache = hf_cache_dir,
            nested_roots = nested_roots,
            materialize_ollama_links = materialize_ollama_links,
            listed_natively = listed_natively,
        )
        if _inventory_physical_identity(str(folder_path)) in hermes_identities:
            # Hermes downloads come from the Hermes scan; walking would list them twice.
            staged = {
                _inventory_physical_identity(row.path) for row in scan_hermes_dir(folder_path)
            }
            custom_models = [
                model
                for model in custom_models
                if _inventory_physical_identity(model.path) not in staged
            ]
        return custom_models

    for folder_path, hf_caches, row_path, recursive in custom_sources:
        try:
            custom_models = run_custom_folder_bounded_sync(
                row_path,
                lambda path = folder_path, caches = hf_caches, rec = recursive: scan_folder(
                    path, caches, rec
                ),
                custom_deadline,
            )
            if custom_models is None:
                continue
        except Exception as e:
            logger.warning(
                "Skipping unreadable scan folder %s: %s",
                short_path_for_log(folder_path),
                scrub_paths(e),
            )
            # Only an OS failure is user-fixable, so only that is shown.
            if isinstance(e, OSError):
                record_scan_failure(row_path, e)
            continue
        note_scan_folder_scanned(row_path, found = bool(custom_models))
        for model in custom_models:
            row = _promote_to_custom_source(model)
            row._scan_root = str(folder_path)
            row._scan_model_id = model.model_id
            local_models.append(row)

    return local_models


def _scan_row_key(row: LocalModelInfo) -> tuple[str, str, Optional[str]]:
    return (row.path, row.model_format, row.format_variant)


def _scan_nested_roots(
    nested_roots: tuple[Path, ...],
    *,
    seen: set[tuple[str, str, Optional[str]]],
    active_hub_cache: Optional[Path],
) -> List[LocalModelInfo]:
    found: List[LocalModelInfo] = []
    for root in nested_roots:
        if len(found) >= _MAX_MODELS_PER_CUSTOM_FOLDER:
            break
        rows = _scan_models_dir(
            root,
            limit = _MAX_MODELS_PER_CUSTOM_FOLDER - len(found),
            entry_limit = _MAX_CUSTOM_FOLDER_ENTRIES,
        ) + _scan_hf_cache(
            root,
            entry_limit = _MAX_CUSTOM_FOLDER_ENTRIES,
            active_cache = False,
            active_hub_cache = active_hub_cache,
        )
        for row in rows:
            key = _scan_row_key(row)
            if key not in seen:
                seen.add(key)
                found.append(row)
    return found


@lru_cache(maxsize = 1)
def _encoder_names() -> tuple[str, ...]:
    from core.inference import diffusion_families, video_sd_cpp

    entries = [*diffusion_families._FLUX2_KLEIN_9B_SD_CPP_TEXT_ENCODERS, video_sd_cpp._LTX23_TE[1:]]
    for family in diffusion_families._FAMILIES:
        entries += family.sd_cpp_text_encoders
    names = {_bare_gguf_name(entry[1]) for entry in entries if entry[1].lower().endswith(".gguf")}
    return tuple(sorted(names - {"", "mmproj"}))


def _bare_gguf_name(name: str) -> str:
    leaf = name.replace("\\", "/").rsplit("/", 1)[-1]
    return re.sub(r"[^a-z0-9]", "", (gguf.gguf_checkpoint_family(leaf) or leaf).lower())


_COMPANION_NAME = re.compile(r"t5|clip|encoder|vae|mmproj", re.IGNORECASE)


def _is_chat_model_beside_media(path: Path, task: Optional[str]) -> bool:
    return (
        task == "text-generation"
        and not _COMPANION_NAME.search(path.name)
        and not _bare_gguf_name(path.name).startswith(_encoder_names())
    )


def _holds_several_models(
    files: list[Path],
    root: Path,
    media_only: bool = False,
) -> bool:
    if gguf.should_group_local_gguf_files([path.name for path in files]):
        return False
    from utils.models.model_config import detect_gguf_model

    # Without the companions no loader picks (a big-endian copy, a drafter).
    files = [f for f in files if detect_gguf_model(str(f), model_root = str(root)) is not None]
    if not files or gguf.should_group_local_gguf_files([path.name for path in files]):
        return False
    from core.inference.video_moe_pair import moe_expert_pair

    from hub.services.models import catalog_classification

    media: set[str] = set()
    chat = False
    for path in files:
        task = catalog_classification._gguf_path_task(path)
        if task not in catalog_classification._LOADABLE_MEDIA_GGUF_TASKS:
            chat = chat or _is_chat_model_beside_media(path, task)
            continue
        # The high and low noise files of Wan 2.2 are one model.
        media.add((moe_expert_pair(path.name) or (path.name,))[0])
        if not gguf.should_group_local_gguf_files(sorted(media)):
            return True
    return chat if media else not media_only


def _with_loose_checkpoints(
    rows: List[LocalModelInfo],
    skipped_dirs: Collection[str],
    known: Iterable[LocalModelInfo] = (),
) -> List[LocalModelInfo]:
    out, listed = list(rows), {row.path for row in (*rows, *known)}
    for row in rows:
        path = Path(row.path)
        if (
            row.partial
            or row.source not in ("models_dir", "lmstudio")
            or path.suffix.lower() in (".gguf", ".safetensors")
            or os.path.normcase(os.path.realpath(path)) in skipped_dirs
            or not _safe_is_dir(path)
        ):
            continue
        if row.model_format != "gguf" and _is_single_checkpoint_dir(path):
            continue
        for file in loose_diffusion_checkpoint_rows(path, entry_limit = _MAX_CUSTOM_FOLDER_ENTRIES):
            if (
                file.size_bytes
                and file.path not in listed
                and len(out) < _MAX_MODELS_PER_CUSTOM_FOLDER
            ):
                listed.add(file.path)
                out.append(file)
    return out


def _scan_plain_models_dir(folder: Path) -> List[LocalModelInfo]:
    rows = _scan_models_dir(folder)
    found = _with_loose_checkpoints(rows, ())
    # The row of a folder shown by its files alone would be a second, unloadable one.
    shown = {Path(row.path).parent for row in found[len(rows) :]}
    return _split_folders_of_several_models(
        [row for row in found if row.model_format != "unknown" or Path(row.path) not in shown],
        folder,
        # API clients load a folder of chat models by the folder's name.
        media_only = True,
    )


def _split_folders_of_several_models(
    rows: List[LocalModelInfo],
    root: Path,
    listed_natively: frozenset[str] = frozenset(),
    media_only: bool = False,
) -> List[LocalModelInfo]:
    """A folder row shows one task, so a video model beside an image model would be on no page."""
    listed = {row.path for row in rows}
    total = len(rows)
    out: List[LocalModelInfo] = []
    for row in rows:
        path = Path(row.path)
        ggufs = (
            model_common._main_gguf_files(path)
            if row.model_format == "gguf"
            and not row.partial
            and row.source in ("models_dir", "lmstudio")
            and _safe_is_dir(path)
            else []
        )
        # Past the cap the files would be cut off; the folder row reaches them all.
        room = _MAX_MODELS_PER_CUSTOM_FOLDER - total
        if (
            not 1 < len(ggufs) <= room
            or not _holds_several_models(ggufs, root, media_only)
            # Its native row stays, so file rows would list the models twice.
            or _inventory_physical_identity(row.path) in listed_natively
        ):
            out.append(row)
            continue
        files = [
            file
            for file in _scan_models_dir(path, entry_limit = _MAX_CUSTOM_FOLDER_ENTRIES)
            if file.model_format == "gguf" and file.path != row.path
        ]
        new = [file for file in files if file.path not in listed]
        # The entry limit can cut the scan short; new also counts the folder's own subfolders.
        if {str(file) for file in ggufs} - {file.path for file in files} or len(new) > room:
            out.append(row)
            continue
        total += len(new)
        listed.update(file.path for file in new)
        out.extend(new)
    return out


def _scan_custom_folder(
    folder_path: Path,
    *,
    hf_caches: Optional[list[tuple[Path, Optional[list]]]] = None,
    variant_states: Optional[download_manifest.VariantStateIndex] = None,
    active_hub_cache: Optional[Path] = None,
    nested_roots: tuple[Path, ...] = (),
    materialize_ollama_links: bool = False,
    listed_natively: frozenset[str] = frozenset(),
) -> List[LocalModelInfo]:
    from utils.models.model_config import detect_gguf_model

    supported_formats: set[ModelFormat] = {"gguf", "safetensors", "adapter"}
    if hf_caches is None:
        hf_caches = [(path, None) for path in hf_cache_scan.scan_folder_hf_caches(folder_path)]

    def _is_supported(m: LocalModelInfo) -> bool:
        # Diffusers pipeline roots land as "unknown" (weights in subdirs), so judge by shape.
        if m.model_format in supported_formats or _is_loose_diffusion_checkpoint_row(m):
            return True
        if m.source == "hf_cache" and _an_older_snapshot_holds_a_gguf(Path(m.path)):
            return True
        path = Path(m.path)
        return (
            _is_diffusers_pipeline_dir(path)
            or _is_single_checkpoint_dir(path)
            or (m.model_format == "unknown" and path.is_dir() and _holds_a_whole_quant_folder(path))
        )

    from hub.utils.comfy_models import comfy_dit_scan_roots, comfy_role_dirs

    comfy_roots = tuple(
        root for root in comfy_dit_scan_roots(folder_path) if root not in nested_roots
    )
    if comfy_roots:
        nested_roots = (*nested_roots, *comfy_roots)
    # ComfyUI role folders (diffusion_models/, vae/) hold models but are not one.
    role_dirs = comfy_role_dirs(folder_path)

    def _is_listed(m: LocalModelInfo) -> bool:
        return _is_supported(m) and (
            not role_dirs or os.path.normcase(os.path.realpath(m.path)) not in role_dirs
        )

    found = (
        _scan_models_dir(
            folder_path,
            limit = _MAX_MODELS_PER_CUSTOM_FOLDER,
            entry_limit = _MAX_CUSTOM_FOLDER_ENTRIES,
        )
        + _merge_artifact_mirror_roots(
            [
                (
                    cache_dir,
                    _scan_hf_cache(
                        cache_dir,
                        entry_limit = _MAX_CUSTOM_FOLDER_ENTRIES,
                        active_cache = False,
                        discovered = discovered,
                        variant_states = variant_states,
                        active_hub_cache = active_hub_cache,
                    ),
                )
                for cache_dir, discovered in hf_caches
            ]
        )
        + _scan_lmstudio_dir(folder_path, entry_limit = _MAX_CUSTOM_FOLDER_ENTRIES)
    )
    generic = [
        m
        for m in _with_loose_checkpoints(found, role_dirs)
        if _is_listed(m)
        if not any(p in (".studio_links", "ollama_links") for p in Path(m.path).parts)
    ]
    if nested_roots:
        generic += [
            m
            for m in _with_loose_checkpoints(
                _scan_nested_roots(
                    nested_roots,
                    seen = {_scan_row_key(m) for m in generic},
                    active_hub_cache = active_hub_cache,
                ),
                role_dirs,
                known = generic,
            )
            if _is_listed(m)
        ]
    selectable = []
    for model in _split_folders_of_several_models(generic, folder_path, listed_natively):
        if model.model_format != "gguf" or model.partial:
            selectable.append(model)
            continue
        path = Path(model.path)
        if path.is_dir():
            # An HF snapshot may keep each quant in its own folder.
            patterns = ("*", "*/*") if model.source == "hf_cache" else ("*",)
            if any(
                detect_gguf_model(str(file), model_root = str(folder_path)) is not None
                for pattern in patterns
                for file in path.glob(pattern)
                if not _safe_is_dir(file) and file.suffix.lower() == ".gguf"
            ):
                selectable.append(model)
        elif detect_gguf_model(model.path, model_root = str(folder_path)) is not None:
            selectable.append(model)

    selectable = gguf.dedupe_custom_gguf_rows(selectable)
    remaining = _MAX_MODELS_PER_CUSTOM_FOLDER - len(selectable)
    if remaining > 0:
        selectable.extend(
            scan_ollama_dir(
                folder_path, limit = remaining, materialize_links = materialize_ollama_links
            )
        )
    for row in selectable:
        row._scan_in_custom_folder = True
    return selectable[:_MAX_MODELS_PER_CUSTOM_FOLDER]


def _promote_to_custom_source(model: LocalModelInfo) -> LocalModelInfo:
    if model.source in {"hf_cache", "ollama", "hermes"}:
        return model
    return model.model_copy(
        update = {
            "source": "custom",
            "model_id": None,
            "inventory_id": _local_inventory_id(
                "custom",
                model.model_format,
                model.path,
                model.format_variant,
            ),
            "capabilities": _capabilities_for_format(
                model.model_format,
                "custom",
                partial = model.partial,
                requires_variant = model.capabilities.requires_variant,
                # Carry can_chat over: rebuilding from format alone restores it on rows ruled out.
                can_chat_override = model.capabilities.can_chat,
            ).model_copy(
                update = {
                    "can_train": model.capabilities.can_train,
                    "train_block_reason": model.capabilities.train_block_reason,
                }
            ),
        }
    )


def custom_folder_identities(folders: list[dict], identity) -> list[str]:
    """Runs under the scan budget: realpath on a hung mount parks the caller."""
    identities = []
    for folder in folders:
        raw = str(folder.get("path", ""))
        resolved = run_custom_folder_bounded_sync(raw, lambda raw = raw: identity(raw))
        identities.append(os.path.normcase(raw.strip()) if resolved is None else resolved)
    return identities


def _list_custom_folders_with_identity() -> list[dict]:
    folders = list_scan_folders()
    return [
        {**folder, "_identity": key}
        for folder, key in zip(folders, custom_folder_identities(folders, _inventory_path_identity))
    ]


async def _load_custom_folders() -> list[dict]:
    try:
        return await asyncio.to_thread(_list_custom_folders_with_identity)
    except Exception as e:
        logger.warning("Could not load custom scan folders: %s", scrub_paths(e))
        return []


def _merge_custom_rows_listed_natively(
    custom_models: List[LocalModelInfo], native_models: List[LocalModelInfo]
) -> tuple[list[LocalModelInfo], list[LocalModelInfo]]:
    native: dict[tuple[str, str], LocalModelInfo] = {}
    for model in native_models:
        if model.source in ("models_dir", "lmstudio", "omlx"):
            native.setdefault((_inventory_physical_identity(model.path), model.model_format), model)
    if not native:
        return list(native_models), list(custom_models)
    replaced: set[int] = set()
    kept_custom: list[LocalModelInfo] = []
    for model in custom_models:
        twin = native.get((_inventory_physical_identity(model.path), model.model_format))
        # A symlink below the scan root is a deliberate alias with its own settings (#10605).
        if twin is None or _local_model_path_is_symlink(_custom_alias_key(model)):
            kept_custom.append(model)
        elif twin.source in ("lmstudio", "omlx") and model.capabilities.can_train:
            # The train picker refuses LM Studio and oMLX rows, so the trainable custom row wins.
            replaced.add(id(twin))
            kept_custom.append(model)
    return [m for m in native_models if id(m) not in replaced], kept_custom


def _copies_with_other_quants(
    kept: LocalModelInfo, copies: list[LocalModelInfo]
) -> list[LocalModelInfo]:
    # The kept row already offers the quants of current and earlier Models folders.
    held = set(kept._scan_gguf_quants).union(
        *(row._scan_gguf_quants for row in copies if not row._scan_in_custom_folder)
    )
    found = []
    for row in copies:
        if (
            row is kept
            or row.partial
            or not row._scan_in_custom_folder
            or row._scan_gguf_quants <= held
        ):
            continue
        held |= row._scan_gguf_quants
        # The id names the repo only, and rows are selected by it.
        copy_id = hashlib.sha256(row.path.encode("utf-8", "surrogatepass")).hexdigest()[:12]
        inventory_id = _local_inventory_id(row.source, "gguf", row.model_id, copy_id)
        found.append(row.model_copy(update = {"inventory_id": inventory_id}))
    return found


def _dedupe_local_models(
    local_models: List[LocalModelInfo], *, keep_other_quants: bool = False
) -> list[LocalModelInfo]:
    """``keep_other_quants`` is for pickers: the API index would let such a copy answer for the repo id."""
    deduped: dict[str, LocalModelInfo] = {}
    cached_ggufs: dict[str, list[LocalModelInfo]] = {}
    custom_models: list[LocalModelInfo] = []
    for model in local_models:
        if model.source == "custom":
            custom_models.append(model)
            continue
        if model.source == "hf_cache" and model.model_id:
            key = "\x00".join(
                (
                    "hf_cache",
                    model.model_id.strip().lower(),
                    model.model_format,
                    model.format_variant or "",
                )
            )
            if keep_other_quants and model.model_format == "gguf":
                cached_ggufs.setdefault(key, []).append(model)
        else:
            row_key = model.inventory_id or model.id
            key = row_key
        existing = deduped.get(key)
        prefer_candidate = existing is None
        if existing is not None:
            if model.partial != existing.partial:
                prefer_candidate = not model.partial
            elif (model.active_cache is True) != (existing.active_cache is True):
                prefer_candidate = model.active_cache is True
            else:
                prefer_candidate = _prefer_complete_larger(
                    model.partial,
                    model.size_bytes,
                    existing.partial,
                    existing.size_bytes,
                )
        if prefer_candidate:
            deduped[key] = model

    other_quants = [
        row
        for key, copies in cached_ggufs.items()
        if len(copies) > 1
        for row in _copies_with_other_quants(deduped[key], copies)
    ]
    native_values, custom_values = _merge_custom_rows_listed_natively(
        _dedupe_custom_local_models(custom_models), [*deduped.values(), *other_quants]
    )
    return sorted(
        native_values + gguf.suppress_grouped_gguf_file_rows(custom_values),
        key = lambda item: item.updated_at or 0,
        reverse = True,
    )


def _filter_hidden_models(local_models: List[LocalModelInfo]) -> list[LocalModelInfo]:
    visible: list[LocalModelInfo] = []
    for model in local_models:
        resolved_cache_path = (
            hf_cache_scan.resolve_hf_cache_realpath(Path(model.path))
            if model.source == "hf_cache"
            else None
        )
        if not is_hidden_model(model.id, model.model_id, model.path, resolved_cache_path):
            visible.append(model)
    return visible


def _filter_and_dedupe_local_models(local_models: List[LocalModelInfo]) -> list[LocalModelInfo]:
    return _dedupe_local_models(_filter_hidden_models(local_models), keep_other_quants = True)


async def _scan_local_models_response(
    models_dir: str,
    custom_folders: list[dict],
    sources: _LocalInventorySources,
    materialize_ollama_links: bool = False,
) -> LocalModelListResponse:
    hf_cache_dir, legacy_hf, hf_default, lm_dirs, ollama_dirs, hermes_dirs, *_ = sources

    allowed_roots: list[Path] = [Path("./models").resolve(), hf_cache_dir]
    if _safe_is_dir(legacy_hf):
        allowed_roots.append(legacy_hf)
    if _safe_is_dir(hf_default):
        allowed_roots.append(hf_default)
    allowed_roots.extend([studio_root(), outputs_root()])

    try:
        models_root = _resolve_allowed_models_dir(models_dir, allowed_roots)
    except ValueError:
        raise _http_error(status_code = 403, detail = "Directory not allowed")

    try:
        local_models = await asyncio.to_thread(
            _collect_models_from_default_sources,
            models_root,
            sources,
            custom_folders,
            materialize_ollama_links = materialize_ollama_links,
        )
        models = await asyncio.to_thread(_filter_and_dedupe_local_models, local_models)
        return LocalModelListResponse(
            models_dir = str(models_root),
            hf_cache_dir = str(hf_cache_dir),
            lmstudio_dirs = [str(d) for d in lm_dirs],
            ollama_dirs = [str(d) for d in ollama_dirs],
            hermes_dirs = [str(d) for d in hermes_dirs],
            models = models,
        )
    except Exception as e:
        logger.error("Error listing local models: %s", scrub_paths(e), exc_info = True)
        raise _http_error(
            status_code = 500,
            detail = f"Failed to list local models: {str(e)}",
        )


def _scan_unsloth_models() -> List[LocalModelInfo]:
    from utils.models.model_config import scan_exported_models, scan_trained_models
    from utils.paths.storage_roots import exports_root, outputs_root

    found = [(name, path) for name, path, _ in scan_trained_models(str(outputs_root()))]
    found += [(name, path) for name, path, _, _ in scan_exported_models(str(exports_root()))]
    rows: List[LocalModelInfo] = []
    for name, raw_path in found:
        path = Path(raw_path)
        # A GGUF export is named by its largest quant; its folder lists every quant.
        if path.suffix.lower() == ".gguf":
            path = path.parent
        try:
            updated_at = path.stat().st_mtime
        except OSError:
            continue
        classified = _classify_local_path(path, "unsloth", display_name = name, updated_at = updated_at)
        rows.extend(_apply_payload_partial(path, classified))
    return _classify_unsloth_models(rows)


def _classify_unsloth_models(models: List[LocalModelInfo]) -> List[LocalModelInfo]:
    try:
        from hub.services.models import catalog_classification

        classified = []
        for model in models:
            task, audio_type = catalog_classification._local_model_classification(model)
            classified.append(model.model_copy(update = {"task": task, "audio_type": audio_type}))
        return classified
    except Exception as e:  # noqa: BLE001 -- classification never breaks the listing
        logger.warning("Could not classify Unsloth model tasks: %s", scrub_paths(e))
        return models


@in_scan_memo
async def list_unsloth_models_response() -> LocalModelListResponse:
    # Off the event loop: classifying a GGUF reads its header.
    try:
        models = await asyncio.to_thread(_scan_unsloth_models)
    except Exception as e:
        logger.error("Error listing Unsloth models: %s", scrub_paths(e), exc_info = True)
        raise _http_error(status_code = 500, detail = f"Failed to list Unsloth models: {str(e)}")
    response = LocalModelListResponse(models_dir = str(outputs_root()), models = models)
    return await _account_local_response(response)


def _parts_with_their_model(models: List[LocalModelInfo]) -> List[LocalModelInfo]:
    if not any(getattr(row, "_scan_holds_parts", False) for row in models):
        return models
    try:
        from hub.services.models.catalog_classification import _LOADABLE_MEDIA_GGUF_TASKS
        from hub.utils.companion_assets import _hosted_component_table
        from hub.utils.model_part_repos import PartRepos

        hosted = _hosted_component_table()

        def holds_parts(row: LocalModelInfo) -> bool:
            return (
                getattr(row, "_scan_holds_parts", False)
                and not row.one_file_ready
                and (row.model_id or "").strip().lower() in hosted
            )

        if not any(map(holds_parts, models)):
            return models
        parts = PartRepos(hf_cache_scan.all_hf_cache_scans())
        listed = [
            row
            for row in models
            if row.source == "hf_cache"
            and row.model_id
            and not row.companion_prefetch
            and not holds_parts(row)
        ]
        names = {row.model_id for row in listed}
        media = {row.model_id for row in listed if row.task in _LOADABLE_MEDIA_GGUF_TASKS}
        needed = parts.needed(media)
        kept = []
        for row in models:
            if holds_parts(row):
                key = row.model_id.strip().lower()
                if key in needed and parts.belongs_to(row.model_id, names, media = media):
                    continue
                if not row.companion_prefetch:
                    if not parts.has_weights(row.model_id):
                        continue
                    alone = parts.alone(row.model_id)
                    row = row.model_copy(
                        update = {
                            "part_of": alone.part_of or None,
                            "missing_parts": list(alone.missing) or row.missing_parts,
                        }
                    )
            kept.append(row)
        return kept
    except Exception as e:  # noqa: BLE001
        logger.warning("Could not match part repositories to their models: %s", scrub_paths(e))
        return models


async def _account_local_response(response):
    models = response.models
    if _account_access().managed_account():
        models = await asyncio.to_thread(_account_access().filter_model_rows, models)
    models = await asyncio.to_thread(_parts_with_their_model, models)
    models = _one_file_rows_by_their_model(models)
    return response if models is response.models else response.model_copy(update = {"models": models})


def _one_file_rows_by_their_model(models: List[LocalModelInfo]) -> List[LocalModelInfo]:
    def renamed(row: LocalModelInfo) -> bool:
        model = getattr(row, "_scan_one_file_of", None)
        return bool(model) and model.lower() != (row.model_id or "").lower()

    if not any(map(renamed, models)):
        return models
    listed: dict[str, bool] = {}
    for row in models:
        if row.source == "hf_cache" and row.active_cache and row.model_id:
            key = row.model_id.lower()
            listed[key] = listed.get(key, False) or not row.partial or row.one_file_ready
    found = []
    for row in models:
        model = row._scan_one_file_of if renamed(row) else None
        if model and (
            model.lower() not in listed or (row.one_file_ready and not listed[model.lower()])
        ):
            row = row.model_copy(
                update = {
                    "id": model if row.id == row.model_id else row.id,
                    "load_id": model if row.load_id == row.model_id else row.load_id,
                    "model_id": model,
                    "display_name": model.split("/")[-1],
                }
            )
        found.append(row)
    return found


@in_scan_memo
async def list_local_models_response(
    models_dir: str = "./models",
    *,
    materialize_ollama_links: bool = False,
    sources: Optional[_LocalInventorySources] = None,
) -> LocalModelListResponse:
    """A caller's sources stay pinned: it validated models_dir against them."""
    requested_sources = sources

    def classify(response: LocalModelListResponse) -> LocalModelListResponse:
        # Classify in the shared worker, off the loop, so waiters don't reread GGUF headers.
        try:
            from hub.services.models import catalog_classification

            models = []
            for model in response.models:
                task, audio_type = catalog_classification._local_model_classification(model)
                workflows = catalog_classification.local_audio_workflows(model, audio_type)
                try:
                    family, problem = catalog_classification.local_media_facts(model, task)
                except Exception as e:  # noqa: BLE001
                    logger.warning("Could not read a local media model: %s", scrub_paths(e))
                    family = problem = None
                models.append(
                    model.model_copy(
                        update = {
                            "task": task,
                            "audio_type": audio_type,
                            "audio_tools": catalog_classification.local_audio_tools(model, task),
                            "media_family": family,
                            "problem": problem,
                            **({"audio_workflows": workflows} if workflows else {}),
                        }
                    )
                )
            try:
                models = _with_one_file_sizes(models)
            except Exception as e:  # noqa: BLE001
                logger.warning("Could not size the one-file models: %s", scrub_paths(e))
            return response.model_copy(update = {"models": models})
        except Exception as e:  # noqa: BLE001 -- classification never breaks the listing
            logger.warning("Could not classify local model tasks: %s", scrub_paths(e))
            return response

    async def scan_and_classify(
        expected_epoch: int, custom_folders: list[dict], sources: _LocalInventorySources
    ) -> LocalModelListResponse:
        response = await _scan_local_models_response(
            models_dir, custom_folders, sources, materialize_ollama_links
        )
        if hf_cache_scan.hf_cache_scans_epoch() != expected_epoch:
            raise _LocalCacheChanged(response)
        classified = await asyncio.to_thread(classify, response)
        # The to_thread await lets a mutation land after the check above.
        if hf_cache_scan.hf_cache_scans_epoch() != expected_epoch:
            raise _LocalCacheChanged(response)
        if models_dir == "./models":
            from hub.services.models import own_model_files
            own_model_files.remember(classified.models, custom_folders, started)
        return classified

    superseded: Optional[LocalModelListResponse] = None
    started = time.monotonic()
    deadline = time.monotonic() + _CUSTOM_FOLDER_SCAN_TIMEOUT_MAX_S
    for _attempt in range(_LOCAL_INVENTORY_MAX_ATTEMPTS):
        deadline_token = _listing_deadline.set(deadline)
        try:
            # Read the epoch first, so later changes are caught by the post-scan check.
            epoch = hf_cache_scan.hf_cache_scans_epoch()
            custom_folders = await _load_custom_folders()
            sources = requested_sources or _local_inventory_sources()
            key: _LocalInventoryKey = (
                _inventory_path_identity(models_dir),
                sources,
                tuple(
                    (
                        folder.get("_identity")
                        or _inventory_path_identity(str(folder.get("path", "")))
                    )
                    + ("\x00r" if folder.get("recursive") else "")
                    for folder in custom_folders
                ),
                epoch,
                materialize_ollama_links,
            )
            try:
                response = await hf_cache_scan.shared_scan(
                    _local_inventory_flights,
                    key,
                    lambda expected_epoch = epoch, folders = custom_folders, roots = sources: (
                        scan_and_classify(expected_epoch, folders, roots)
                    ),
                )
                return await _account_local_response(response)
            except _LocalCacheChanged as changed:
                superseded = changed.response
                continue
        finally:
            _listing_deadline.reset(deadline_token)

    logger.warning("Local inventory kept racing cache invalidations; serving the last scan")
    return await _account_local_response(await asyncio.to_thread(classify, superseded))


def _with_one_file_sizes(models: List[LocalModelInfo]) -> List[LocalModelInfo]:
    from hub.services.models.catalog_classification import _LOADABLE_MEDIA_GGUF_TASKS

    def may_be_one_file(row: LocalModelInfo) -> bool:
        return (
            row.source == "hf_cache"
            and row.model_format == "unknown"
            and bool(row.model_id)
            and row.task in _LOADABLE_MEDIA_GGUF_TASKS
            and not row.companion_prefetch
        )

    if not any(map(may_be_one_file, models)):
        return models
    from hub.utils.model_files_here import ModelFilesHere, one_file_model_id

    files_here = ModelFilesHere(hf_cache_scan.all_hf_cache_scans())
    found = []
    for row in models:
        repo = files_here.holds(row.model_id, row.path) if may_be_one_file(row) else None
        if repo is not None:
            own, elsewhere, missing = files_here.one_file_model(row.model_id, repo)
            # An unfinished file beside a whole model belongs to something else.
            named = missing is not None and (bool(missing) or not row._scan_unfinished)
            row = row.model_copy(
                update = {
                    "total_size_bytes": own + elsewhere if elsewhere else None,
                    "elsewhere_size_bytes": elsewhere or None,
                    "one_file_ready": missing == () and not row._scan_unfinished,
                    "missing_parts": [] if row._scan_unfinished else list(missing or ()),
                }
            )
            if named and not row._scan_gguf_unfinished and row.active_cache:
                row._scan_one_file_of = one_file_model_id(row.model_id)
        found.append(row)
    return found


def get_models_folder_response() -> dict:
    path = _resolve_hf_cache_dir()
    # HF builds its cache lazily; create it so "Open folder" works before a download.
    try:
        path.mkdir(parents = True, exist_ok = True)
    except OSError as e:
        raise _http_error(
            status_code = 500,
            detail = f"Failed to create models folder: {path}: {e}",
        ) from e
    if not path.is_dir():
        raise _http_error(
            status_code = 500,
            detail = f"Models folder path is not a directory: {path}",
        )
    return {"path": str(path)}


def get_scan_folders_response() -> dict:
    folders = list_scan_folders()
    # Opening the dialog is how a fixed folder clears, so recheck the bad ones.
    refresh_failed_scan_folders(folders)
    return {"folders": annotate_scan_folders(folders)}


def add_scan_folder_response(path: str, recursive: Optional[bool] = None) -> dict:
    path = _account_access().private_directory(path, "")
    try:
        folder, inserted = add_scan_folder_with_status(_coerce_scan_folder_path(path), recursive)
    except ValueError as e:
        logger.warning(
            "Scan folder rejected: %s (path=%s)", scrub_paths(e), short_path_for_log(path)
        )
        raise _http_error(status_code = 400, detail = str(e))
    logger.info("Scan folder added: %s", short_path_for_log(folder.get("path")))
    if inserted:
        from core.inference.local_model_resolver import invalidate_index, warm_index_soon
        invalidate_index()
        warm_index_soon()
    return folder


LAUNCH_MODELS_DIRS_ENV = "UNSLOTH_STUDIO_MODELS_DIRS"


def register_launch_scan_folders(raw: Optional[str] = None) -> list[str]:
    if raw is None:
        raw = os.environ.get(LAUNCH_MODELS_DIRS_ENV, "")
    added: list[str] = []
    for path in (p.strip() for p in raw.split(os.pathsep)):
        if not path:
            continue
        try:
            folder, inserted = add_scan_folder_with_status(_coerce_scan_folder_path(path))
        except ValueError as e:
            logger.warning(
                "--models-dir folder skipped: %s (path=%s)",
                scrub_paths(e),
                short_path_for_log(path),
            )
            continue
        if inserted:
            added.append(folder["path"])
            logger.info(
                "Scan folder added from --models-dir: %s", short_path_for_log(folder["path"])
            )
    if added:
        from core.inference.local_model_resolver import invalidate_index
        invalidate_index()
    return added


def remove_scan_folder_response(folder_id: int) -> dict:
    path = next((f["path"] for f in list_scan_folders() if f["id"] == folder_id), None)
    removed = remove_scan_folder(folder_id)
    if removed:
        if path:
            forget_local_folders(path)
        logger.info("Scan folder removed: id=%s", folder_id)
        from core.inference.local_model_resolver import invalidate_index, warm_index_soon

        invalidate_index()
        warm_index_soon()
    return {"ok": True}
