# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Cached model inventory."""

from __future__ import annotations


import json
import os
import asyncio
import contextvars
import functools
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from collections import OrderedDict
from pathlib import Path
from typing import NamedTuple, Optional

from core.inference.lfm3_speech import has_lfm3_codec
from loggers import get_logger
from utils.scan_memo import in_scan_memo

from hub.schemas.inventory import ModelFormat
from hub.utils import inventory_scan as hf_cache_scan
from hub.utils import download_manifest, download_registry
from hub.utils.hf_cache_state import snapshot_selection_key
from hub.utils.host_paths import scrub_paths
from hub.utils.snapshot_filters import (
    snapshot_download_blob_hashes,
    snapshot_download_size,
)
from hub.services.models.common import (
    PRECISION_FOLDERS_TRAIN_BLOCK_REASON,
    _capabilities_for_format,
    _classify_non_gguf_model_format,
    _diffusers_pipeline_artifact_kind,
    _gguf_variant_state_summary,
    _is_adapter_weight_name,
    _is_checkpoint_weight_name,
    _local_transformers_can_chat,
    _is_training_artefact_name,
    _is_gguf_filename,
    _is_main_gguf_filename,
    _is_mmproj_filename,
    _is_mtp_drafter_path,
    _is_transformers_safetensors_weight_name,
    _local_inventory_id,
    _local_path_can_chat,
    _runtime_for_format,
)

# Imported at module scope so a broken import surfaces at startup instead of silently emptying the inventory: the scan loop swallows per-repo exceptions. Lives under utils, not utils.models, to avoid the eager model-config imports in utils/models/__init__.py.
from utils.paths.path_utils import file_contents_available_locally, is_appledouble_metadata
from utils.audio_tokens import detect_local_tts_audio_type
from utils.checkpoint_config import holds_mistral_release
from utils.hidden_models import (
    is_audio_cpp_repo_id,
    is_curated_stt_repo_id,
    is_curated_tts_repo_id,
    is_decision_api_model,
    is_hidden_model,
    is_selected_embedder,
)

logger = get_logger(__name__)

_repo_size_cache: "OrderedDict[tuple[str, str, str], tuple[int, frozenset[str], float]]" = (
    OrderedDict()
)
_repo_size_neg_cache: "OrderedDict[tuple[str, str, str], float]" = OrderedDict()
_REPO_SIZE_CACHE_MAX = 256
_REPO_SIZE_POS_TTL = 60.0
_REPO_SIZE_NEG_TTL = 60.0
_MODEL_METADATA_TIMEOUT_SECONDS = 5.0
_repo_size_cache_lock = threading.Lock()


class _CachedInventoryScan(NamedTuple):
    rows: list[dict]
    confirmed: bool


_cached_inventory_flights: dict[
    tuple[asyncio.AbstractEventLoop, tuple[str, int]], asyncio.Task[list[dict]]
] = {}

# Own pool: on the default executor a cold walk queued every asyncio.to_thread caller (#14038).
_CACHED_INVENTORY_POOL = ThreadPoolExecutor(
    max_workers = 2, thread_name_prefix = "cached-inventory-scan"
)


async def _inventory_scan_thread(fn, /, *args):
    """``asyncio.to_thread`` on the inventory pool, context variables carried along."""
    loop = asyncio.get_running_loop()
    call = functools.partial(contextvars.copy_context().run, fn, *args)
    return await loop.run_in_executor(_CACHED_INVENTORY_POOL, call)


# Retrying a superseded scan is only worth it while invalidations are occasional; past this the endpoint has to answer instead of restarting the walk forever.
_INVENTORY_SCAN_MAX_ATTEMPTS = 8
# Last scan per inventory name that confirmed its epoch, served when the cap is hit.
_last_confirmed_inventory: dict[str, list[dict]] = {}

# Identity for a cached file with no HF blob: on Windows without Developer Mode hf moves the blob into snapshots/ and leaves blobs/ empty.
_LOCAL_SIZE_IDENTITY_PREFIX = "size:"


def _prequant_stands_in(repo_id: str) -> bool:
    from core.inference.diffusion_prequant import cached_prequant_stands_in
    return cached_prequant_stands_in(repo_id)


def _account_access():
    """Imported on use: the CLI reads this inventory without FastAPI, which account_access needs."""
    from hub.services.models import account_access
    return account_access


def get_repo_snapshot_metadata_cached(
    repo_id: str, hf_token: Optional[str] = None
) -> tuple[int, frozenset[str]]:
    token_fp = hf_cache_scan.token_fingerprint(hf_token)
    cache_key = (repo_id, token_fp, "snapshot")
    with _repo_size_cache_lock:
        cached = _repo_size_cache.get(cache_key)
        if cached is not None:
            total, blob_hashes, ts = cached
            if (time.monotonic() - ts) < _REPO_SIZE_POS_TTL:
                _repo_size_cache.move_to_end(cache_key)
                return total, blob_hashes
            del _repo_size_cache[cache_key]
        neg_ts = _repo_size_neg_cache.get(cache_key)
        if neg_ts is not None and (time.monotonic() - neg_ts) < _REPO_SIZE_NEG_TTL:
            return 0, frozenset()
    try:
        from huggingface_hub import HfApi

        info = HfApi(token = hf_token).model_info(
            repo_id,
            files_metadata = True,
            timeout = _MODEL_METADATA_TIMEOUT_SECONDS,
        )
        total = snapshot_download_size(info.siblings)
        blob_hashes = snapshot_download_blob_hashes(info.siblings)
    except Exception as e:
        logger.warning(
            "Failed to get repo size for %s: %s",
            repo_id,
            download_registry.scrub_secrets(str(e), hf_token = hf_token),
        )
        with _repo_size_cache_lock:
            _repo_size_neg_cache[cache_key] = time.monotonic()
            _repo_size_neg_cache.move_to_end(cache_key)
            while len(_repo_size_neg_cache) > _REPO_SIZE_CACHE_MAX:
                _repo_size_neg_cache.popitem(last = False)
        return 0, frozenset()
    with _repo_size_cache_lock:
        _repo_size_cache[cache_key] = (total, blob_hashes, time.monotonic())
        _repo_size_cache.move_to_end(cache_key)
        _repo_size_neg_cache.pop(cache_key, None)
        while len(_repo_size_cache) > _REPO_SIZE_CACHE_MAX:
            _repo_size_cache.popitem(last = False)
    return total, blob_hashes


_mlx_plan_cache: OrderedDict = OrderedDict()


def _cached_mlx_siblings(repo_id):
    from huggingface_hub.hf_api import RepoSibling

    # The raw tree retains LFS SHA256s, not just Git pointer IDs.
    from huggingface_hub._tree_cache import read_tree_cache
    from hub.utils.hf_cache_state import preferred_repo_cache_dirs

    for entry in preferred_repo_cache_dirs("model", repo_id):
        snapshot = hf_cache_scan.default_ref_snapshot(entry)
        tree = read_tree_cache(str(entry), snapshot.name) if snapshot is not None else None
        if tree:
            return [
                RepoSibling(rfilename = path, size = item.size, blob_id = item.lfs_sha256 or item.blob_id)
                for path, item in tree.items()
            ]
    return []


def get_mlx_load_plan_cached(repo_id: str, hf_token: Optional[str] = None):
    from hub.utils.snapshot_filters import blob_hashes_for_siblings, mlx_load_siblings
    from huggingface_hub import HfApi

    key = (repo_id, hf_cache_scan.token_fingerprint(hf_token))
    with _repo_size_cache_lock:
        cached = _mlx_plan_cache.get(key)
        if cached is not None and time.monotonic() - cached[1] < _REPO_SIZE_POS_TTL:
            _mlx_plan_cache.move_to_end(key)
            return cached[0]
    try:
        siblings = (
            HfApi(token = hf_token)
            .model_info(
                repo_id,
                files_metadata = True,
                timeout = _MODEL_METADATA_TIMEOUT_SECONDS,
            )
            .siblings
        )
    except Exception:
        try:
            siblings = _cached_mlx_siblings(repo_id)
        except Exception:
            siblings = []
    siblings = mlx_load_siblings(siblings)
    files = tuple(
        download_manifest.ExpectedFile(
            path = item.rfilename,
            size = int(item.size or 0),
            sha256 = getattr(getattr(item, "lfs", None), "sha256", None),
        )
        for item in siblings
    )
    plan = (sum(file.size for file in files), blob_hashes_for_siblings(siblings), files)
    if not siblings and cached is not None:
        plan = cached[0]
    with _repo_size_cache_lock:
        _mlx_plan_cache[key] = (plan, time.monotonic())
        _mlx_plan_cache.move_to_end(key)
        while len(_mlx_plan_cache) > _REPO_SIZE_CACHE_MAX:
            _mlx_plan_cache.popitem(last = False)
    return plan


def all_hf_cache_scans():
    return hf_cache_scan.all_hf_cache_scans()


def _blob_key(file_obj, fallback: str) -> str:
    """Key existing files by inode: no-symlink snapshot paths are their own blob_path, and reuse hard links them."""
    blob_path = getattr(file_obj, "blob_path", None)
    if not blob_path:
        return fallback
    try:
        st = Path(blob_path).stat()
    except OSError:
        return str(blob_path)
    return f"inode:{st.st_dev}:{st.st_ino}" if st.st_ino else str(blob_path)


def repo_unique_size_bytes(repo_info) -> int:
    """Every file across revisions, each stored copy counted once (see ``_blob_key``)."""
    unique: dict[str, int] = {}
    for revision in repo_info.revisions:
        rev_id = getattr(revision, "commit_hash", None) or str(id(revision))
        for f in cached_repo_files(revision):
            unique[_blob_key(f, f"{rev_id}:{f.file_name}")] = int(f.size_on_disk or 0)
    return sum(unique.values())


def _repo_gguf_size_bytes(repo_info) -> int:
    """Sum primary GGUF blob sizes across revisions, deduped by blob path (HF hardlinks shared blobs); mmproj is excluded so a vision-adapter-only repo isn't classed as GGUF."""
    unique_blobs: dict[str, int] = {}
    for revision in repo_info.revisions:
        rev_id = getattr(revision, "commit_hash", None) or str(id(revision))
        for f in cached_repo_files(revision):
            # Snapshot-relative: only the directory marks an MTP/ drafter as a companion.
            name = _cached_repo_file_name(f)
            if _is_main_gguf_filename(name):
                unique_blobs[_blob_key(f, f"{rev_id}:{name}")] = f.size_on_disk or 0
    return sum(unique_blobs.values())


def _repo_has_gguf_files(repo_info) -> bool:
    return _repo_gguf_size_bytes(repo_info) > 0


def _blob_mtime(file_obj) -> float:
    ts = getattr(file_obj, "blob_last_modified", None)
    if isinstance(ts, (int, float)) and ts > 0:
        return float(ts)
    blob_path = getattr(file_obj, "blob_path", None)
    if blob_path:
        try:
            return float(Path(blob_path).stat().st_mtime)
        except OSError:
            pass
    return 0.0


def _repo_gguf_last_modified(repo_info) -> float:
    latest = 0.0
    for revision in repo_info.revisions:
        for f in cached_repo_files(revision):
            name = _cached_repo_file_name(f)
            if _is_main_gguf_filename(name) or (
                _is_gguf_filename(name)
                and (_is_mmproj_filename(name) or _is_mtp_drafter_path(name))
            ):
                latest = max(latest, _blob_mtime(f))
    return latest


def _repo_has_mmproj(repo_info) -> bool:
    # Only an actual GGUF projector makes a repo vision-capable; a non-GGUF sidecar (e.g. mmproj_config.json) does not, and the runtime's projector detection is GGUF-only.
    return any(
        _is_gguf_filename(f.file_name) and _is_mmproj_filename(f.file_name)
        for revision in repo_info.revisions
        for f in cached_repo_files(revision)
    )


def _cached_repo_file_name(file_obj) -> str:
    file_path = getattr(file_obj, "file_path", None)
    if file_path:
        try:
            path = Path(file_path)
            parts = path.parts
            snapshots_idx = max(i for i, part in enumerate(parts) if part == "snapshots")
            if len(parts) > snapshots_idx + 2:
                return Path(*parts[snapshots_idx + 2 :]).as_posix()
        except Exception:
            pass
    return str(getattr(file_obj, "file_name", "")).replace("\\", "/")


def cached_repo_files(revision) -> list:
    """``revision.files`` without the Finder metadata companions. Every classification below reads these by name, and a "._" companion carries the described file's own name, so it answers each one the way the real file does."""
    return [
        f
        for f in getattr(revision, "files", ()) or ()
        if not is_appledouble_metadata(Path(getattr(f, "file_path", "")))
    ]


def _is_real_cache_blob(blob: Optional[Path], repo_dir: Optional[Path]) -> bool:
    """True only for a real cache blob at ``<repo_dir>/blobs/<etag>``. A no-symlink ``snapshots/`` file (name is the filename, not an etag) or a repo's own ``blobs/`` subdir is not the cache blob store."""
    if blob is None or repo_dir is None:
        return False
    try:
        parent = blob.parent.resolve(strict = False)
        store = (repo_dir / "blobs").resolve(strict = False)
        return parent == store or parent.samefile(store)
    except OSError:
        return False


def _cached_blob_hash(blob_path, repo_path = None) -> Optional[str]:
    """The cache blob hash (etag) for a cached file, or None when there is no blob. Only a real blob under the repo's ``blobs/`` dir has name == hash; a moved no-symlink ``snapshots/`` file is "no blob", so the caller uses a size identity."""
    path = Path(blob_path)
    repo_dir = Path(repo_path) if repo_path is not None else None
    return path.name if _is_real_cache_blob(path, repo_dir) else None


def local_size_identity(size: int) -> str:
    """Identity for a cached file whose blob hash is unknowable: its size. Re-hashing multi-GB GGUFs on the inventory hot path is not viable, and a ``size:`` token never collides with a hex hash."""
    return f"{_LOCAL_SIZE_IDENTITY_PREFIX}{int(size)}"


def _repo_gguf_blob_map(
    repo_info,
    *,
    include_companions: bool = False,
    snapshot_hashes = None,
) -> dict[str, set[str]]:
    """Map each cached GGUF file's repo-relative name to the SET of its local identities across all revisions. An identity is the file's blob hash; when the cache holds no blob (Windows without Developer Mode) it is the hash *snapshot_hashes* reports for the file at its snapshot commit, else a size identity. BOTH old and new revision blobs are kept (a set), so the diff treats the file as current when the remote ``main`` blob is in any cached revision. Main GGUF only by default; update checks opt into companions to compare a shared mmproj/MTP blob too."""
    blob_map: dict[str, set[str]] = {}
    repo_path = getattr(repo_info, "repo_path", None)
    for revision in repo_info.revisions:
        for f in cached_repo_files(revision):
            name = _cached_repo_file_name(f)
            if include_companions:
                if not _is_gguf_filename(name):
                    continue
            elif not _is_main_gguf_filename(name):
                continue
            blob_path = getattr(f, "blob_path", None)
            if not blob_path:
                continue
            identity = _cached_blob_hash(blob_path, repo_path)
            if identity is None and snapshot_hashes is not None:
                identity = snapshot_hashes(revision.commit_hash).get(name)
            if identity is None:
                size = int(getattr(f, "size_on_disk", 0) or 0)
                if size <= 0:
                    continue
                identity = local_size_identity(size)
            blob_map.setdefault(name, set()).add(identity)
    return blob_map


def _prefer_cache_row(candidate: dict, existing: Optional[dict]) -> bool:
    if existing is None:
        return True
    candidate_partial = bool(candidate.get("partial"))
    existing_partial = bool(existing.get("partial"))
    if candidate_partial != existing_partial:
        return not candidate_partial
    candidate_active = bool(candidate.get("active_cache"))
    existing_active = bool(existing.get("active_cache"))
    if candidate_active != existing_active:
        return candidate_active
    return int(candidate.get("size_bytes") or 0) > int(existing.get("size_bytes") or 0)


class _LoadIdentity(NamedTuple):
    """A row's load target and the directory it lands in. *load_snapshot* is not always ``Path(load_id)``: a *load_id* left as the repo id resolves through ``refs/main``, so the row describes THAT snapshot."""

    load_id: str
    active_cache: bool
    load_snapshot: Optional[Path]


def _resolve_load_identity(
    repo_id: str,
    *,
    repo_path: Optional[Path] = None,
    snapshot_path: Optional[Path] = None,
    active_hub_cache: Optional[Path] = None,
    payload_snapshots: Optional[frozenset[str]] = None,
) -> _LoadIdentity:
    """Single answer to "what will this row load, and from which directory". The partial flag, the metadata probe and the load id must agree on one directory, so resolve it once here. *snapshot_path* becomes the load identity whenever the repo id will not resolve, so pass a snapshot holding this row's payload, not merely the newest. *payload_snapshots* is every snapshot that does; None means the caller does not track them, so *snapshot_path* is trusted."""
    load_id = repo_id
    active_cache = True
    if repo_path is not None:
        try:
            if active_hub_cache is None:
                from utils.hf_cache_settings import get_hf_cache_paths
                active_hub_cache = get_hf_cache_paths().hub_cache
            active_root = active_hub_cache.resolve(strict = False)
            cached_root = repo_path.parent.resolve(strict = False)
            if cached_root != active_root:
                active_cache = False
                load_id = str(snapshot_path or repo_path.resolve(strict = False))
        except (OSError, RuntimeError, ValueError):
            active_cache = False
            load_id = str(snapshot_path or repo_path)
    default_snapshot: Optional[Path] = None
    if (
        load_id == repo_id
        and snapshot_path is not None
        and repo_path is not None
        and (payload_snapshots is None or str(snapshot_path) in payload_snapshots)
    ):
        default_snapshot = hf_cache_scan.default_ref_snapshot(repo_path)
        # No usable refs/main: from_pretrained would fail offline or fetch HEAD, so pin the payload.
        if (
            default_snapshot is None
            or (payload_snapshots and str(default_snapshot) not in payload_snapshots)
            # refs/main can land on a torn revision, so keep the id only if it lands on a complete one.
            or (
                default_snapshot != snapshot_path
                and not hf_cache_scan.snapshot_holds_a_complete_payload(
                    default_snapshot, quants = False
                )
                and hf_cache_scan.snapshot_holds_a_complete_payload(snapshot_path, quants = False)
            )
        ):
            load_id = str(snapshot_path)
    load_snapshot = (default_snapshot or snapshot_path) if load_id == repo_id else snapshot_path
    return _LoadIdentity(load_id, active_cache, load_snapshot)


def _cache_inventory_fields(
    repo_id: str,
    model_format: ModelFormat,
    *,
    repo_path: Optional[Path] = None,
    snapshot_path: Optional[Path] = None,
    active_hub_cache: Optional[Path] = None,
    partial: bool = False,
    requires_variant: bool = False,
    payload_snapshots: Optional[frozenset[str]] = None,
    identity: Optional[_LoadIdentity] = None,
    gguf_snapshot: Optional[Path] = None,
    repo_info = None,
    hidden_infra: bool = False,
    companion: bool = False,
    stt_only: bool = False,
    tts_only: bool = False,
    precision_folder: Optional[Path] = None,
) -> dict:
    """Load identity plus the capability block for one cache row. The SOLE producer of a row's ``capabilities``: every flag is derived from the snapshot this row describes, so add new flags here rather than patching them on afterwards. *identity* is accepted already resolved so it cannot be resolved twice to different answers."""
    if identity is None:
        identity = _resolve_load_identity(
            repo_id,
            repo_path = repo_path,
            snapshot_path = snapshot_path,
            active_hub_cache = active_hub_cache,
            payload_snapshots = payload_snapshots,
        )
    # The directory this row loads from: the non-GGUF scan passes only identity, so snapshot_path alone classified nothing.
    classify_snapshot = precision_folder or identity.load_snapshot or snapshot_path
    can_chat_override = None
    if classify_snapshot is not None:
        if model_format == "adapter":
            can_chat_override = _local_path_can_chat(classify_snapshot)
        elif model_format in {"safetensors", "checkpoint"}:
            can_chat_override = _local_transformers_can_chat(classify_snapshot)
    capabilities = _capabilities_for_format(
        model_format,
        "hf_cache",
        partial = partial,
        requires_variant = requires_variant,
        # cached encoders classify their config; adapters classify the selected snapshot's exact base.
        can_chat_override = can_chat_override,
        gguf_path = (gguf_snapshot or classify_snapshot) if model_format == "gguf" else None,
        checkpoint_path = classify_snapshot,
    ).model_dump()
    if model_format == "gguf" and (
        hf_cache_scan.snapshot_has_gguf_projector(gguf_snapshot)
        if gguf_snapshot is not None
        else repo_info is not None and _repo_has_mmproj(repo_info)
    ):
        capabilities["supports_vision"] = True
    # Qwen3-ASR's required mmproj is an audio projector, not a vision one, and stt_only covers any repo whose config sniffs as Whisper, curated or not: a third-party checkpoint or a user's own fine-tune is just as unchattable. can_chat is what auto-load and the chat picker filter on, neither of which looks at the task, so task-scoping alone would leave curated STT rows eligible for chat auto-load.
    if stt_only or is_curated_stt_repo_id(repo_id) or is_audio_cpp_repo_id(repo_id):
        capabilities["supports_vision"] = False
        capabilities["can_chat"] = False
    # The codec probe covers uncurated safetensors copies and native audio architectures are passed explicitly; a GGUF repo ships no tokenizer_config to probe, so the curated ids answer for those.
    if tts_only or is_curated_tts_repo_id(repo_id):
        capabilities["can_chat"] = False
    if hidden_infra:
        capabilities["can_chat"] = False
    # A VAE / text-encoder mirror holds no language model. Set HERE rather than left to the row's companion flag alone: startup auto-load filters on capabilities.can_chat, not on that flag.
    if companion:
        capabilities["can_chat"] = False
    if precision_folder is not None:
        capabilities.update(
            can_train = False,
            supports_lora = False,
            train_block_reason = PRECISION_FOLDERS_TRAIN_BLOCK_REASON,
        )
    return {
        "inventory_id": _local_inventory_id("cache", model_format, repo_id),
        "load_id": identity.load_id,
        "active_cache": identity.active_cache,
        "model_format": model_format,
        "runtime": _runtime_for_format(model_format),
        "format_variant": None,
        "capabilities": capabilities,
    }


def invalidate_hf_cache_scans() -> None:
    hf_cache_scan.invalidate_hf_cache_scans()


def _is_hidden_infra_repo(*values: str | None) -> bool:
    """True for infra-only repos (the RAG embedder, the llama.cpp install validation probe, Decision API models) that are cached as a side effect of Unsloth itself and are not usable chat models."""
    return is_hidden_model(*values)


def _cached_row_companion(repo_id: str, snapshot: Optional[Path] = None) -> bool:
    """Whether this row is infrastructure for another load, not a checkpoint. Same classifier the models API uses. The chat picker is backed by THIS endpoint, so a flag set only on the legacy route arrives as undefined here and the filter never fires, the same trap ``single_file`` fell into below. Best-effort: a classification failure never hides a row."""
    try:
        from core.inference.diffusion_families import sd_cpp_companion_only_repo_ids

        normalized = (repo_id or "").strip().lower()
        if normalized in sd_cpp_companion_only_repo_ids():
            return True

        from core.inference.native_audio import NATIVE_AUDIO_COMPANION_REPOS

        native_companions = {
            companion.strip().lower()
            for companions in NATIVE_AUDIO_COMPANION_REPOS.values()
            for companion in companions
        }
        if normalized in native_companions:
            return True

        # MOSS Local may name a different compatible tokenizer, so classify the codec architecture too or that dynamically resolved companion surfaces as a chat checkpoint.
        config = _read_json_object(snapshot / "config.json") if snapshot is not None else {}
        model_type = str(config.get("model_type") or "").strip().lower()
        if model_type in {
            "moss-audio-tokenizer",
            "moss-audio-tokenizer-nano",
            "moss_audio_tokenizer",
            "speech_tokenizer",
            "higgs_audio_v2_tokenizer",
        }:
            return True
        architectures = config.get("architectures")
        return isinstance(architectures, list) and any(
            str(name) in {"MossAudioTokenizerModel", "HiggsAudioV2TokenizerModel"}
            for name in architectures
        )
    except Exception:  # noqa: BLE001 -- a classification failure never hides a row
        return False


_AUDIO_ONLY_GGUF_TASKS = frozenset(
    {
        "text-to-speech",
        "text-to-audio",
        "automatic-speech-recognition",
        "audio-to-audio",
        # Foreign ASR GGUFs (parakeet.cpp): not chat, and no Unsloth page can load them (#16273).
        "speech-recognition-unsupported",
    }
)


def _cached_row_task(
    repo_info,
    *,
    gguf: bool,
    selected: Optional[Path] = None,
) -> Optional[str]:
    """Pipeline task for a cached row, from the same classifiers the models API uses. The Images/Video pickers filter On Device rows on this and the chat picker routes a diffusion pick by it, so a row that arrives without one is dropped from those lists entirely."""
    try:
        # Module-qualified: rebinding these names re-points a load that resolved to routes.models before the move, which verify_import_hoist.py blocks.
        from hub.services.models import catalog_classification
        return (
            catalog_classification._repo_gguf_task(repo_info, selected)
            if gguf
            else catalog_classification._cached_repo_task(repo_info, selected)
        )
    except Exception:  # noqa: BLE001 -- a classification failure never hides a row
        return None


def _cached_row_is_diffusers(repo_info, selected: Optional[Path]) -> bool:
    try:
        from hub.services.models.catalog_classification import _repo_is_diffusers
        return _repo_is_diffusers(repo_info, selected)
    except Exception:
        return False


def _variant_state_repositories(cache_scans):
    for cache_scan in cache_scans:
        for repo in cache_scan.repos:
            try:
                if str(repo.repo_type) == "model":
                    yield "model", repo.repo_id, Path(repo.repo_path).parent
            except Exception:
                continue


def _scan_cached_gguf(
    *, cache_scans: Optional[list] = None, active_hub_cache: Optional[Path] = None
) -> list[dict]:
    """Synchronous HF-cache disk walk for GGUF repos; runs in a worker thread."""
    if cache_scans is None:
        cache_scans = all_hf_cache_scans()
    if active_hub_cache is None:
        from utils.hf_cache_settings import get_hf_cache_paths
        active_hub_cache = get_hf_cache_paths().hub_cache
    try:
        variant_states = download_manifest.build_variant_state_index(
            _variant_state_repositories(cache_scans),
            active_hub_cache = active_hub_cache,
        )
    except Exception as e:
        # The index is built once for the whole scan and outside the per-repository try, so one undecodable cache directory name, hashed for the repo key, answered 500 with every valid row hidden.
        logger.warning("Could not build shared cached-GGUF state index: %s", scrub_paths(e))
        variant_states = None

    seen_lower: dict[str, dict] = {}
    repo_cache_roots: dict[str, set[Path]] = {}
    for hf_cache in cache_scans:
        for repo_info in hf_cache.repos:
            try:
                if str(repo_info.repo_type) != "model":
                    continue
                repo_id = repo_info.repo_id
                repo_path = Path(repo_info.repo_path)
                variant_state = (
                    variant_states.for_repo(
                        "model",
                        repo_id,
                        hub_cache = repo_path.parent,
                    )
                    if variant_states is not None
                    else None
                )
                snapshot_path = _cached_model_snapshot_path(repo_path)
                total_size = _repo_gguf_size_bytes(repo_info)
                has_variant_state, variant_state_size = _gguf_variant_state_summary(
                    repo_id,
                    hub_cache = repo_path.parent,
                    variant_state = variant_state,
                )
                is_hidden_infra = _is_hidden_infra_repo(
                    repo_id,
                    str(repo_path),
                    str(snapshot_path) if snapshot_path is not None else None,
                )
                is_curated_stt = is_curated_stt_repo_id(repo_id) or is_audio_cpp_repo_id(repo_id)
                # Hide infra repos unless the user downloaded a variant (variant state only exists for user downloads); curated STT, Decision API and Settings-picked embedder repos stay as management rows.
                if (
                    is_hidden_infra
                    and not is_curated_stt
                    and not has_variant_state
                    and not is_decision_api_model(repo_id)
                    and not is_selected_embedder(repo_id)
                ):
                    continue
                if total_size == 0 and not has_variant_state:
                    continue
                # Must run after the skips above and before the partial walk it scopes.
                gguf_snapshot, gguf_payload_snapshots = _repo_gguf_payload_snapshots(repo_info)
                # Resolved before the row is classified: a load_id left as the repo id resolves through refs/main, which can name an older revision than the newest payload snapshot.
                gguf_identity = _resolve_load_identity(
                    repo_id,
                    repo_path = repo_path,
                    snapshot_path = gguf_snapshot or snapshot_path,
                    active_hub_cache = active_hub_cache,
                    payload_snapshots = gguf_payload_snapshots,
                )
                partial = hf_cache_scan.is_gguf_repo_partial(
                    repo_id,
                    repo_path,
                    snapshot_dir = gguf_snapshot,
                    variant_state = variant_state,
                )
                if total_size == 0 and not partial:
                    continue
                key = repo_id.lower()
                existing = seen_lower.get(key)
                last_modified = _repo_gguf_last_modified(repo_info)
                row_task = _cached_row_task(
                    repo_info,
                    gguf = True,
                    selected = gguf_identity.load_snapshot or gguf_snapshot,
                )
                row_audio_type = None
                row_audio_workflows = None
                if row_task in ("text-to-speech", "audio-to-audio"):
                    try:
                        from hub.services.models import catalog_classification

                        row_audio_type = catalog_classification._repo_gguf_audio_type(
                            repo_info, gguf_identity.load_snapshot or gguf_snapshot
                        )
                        if row_task == "audio-to-audio" and row_audio_type != "audiocpp_sep":
                            row_audio_type = None
                        if row_audio_type in ("audiocpp_tts", "audiocpp_sep"):
                            row_audio_workflows = catalog_classification._gguf_path_audio_workflows(
                                gguf_identity.load_snapshot
                                or gguf_snapshot
                                or Path(repo_info.repo_path),
                                (repo_id,),
                            )
                    except Exception:
                        pass
                row_size = max(total_size, variant_state_size)
                # An artifact mirror's diffusers folders IN THIS ROOT are listed nowhere else (see
                # _scan_cached_models), and this row's whole-repo delete removes them, so the row counts them. A copy
                # in another root is that root's own companion row: a delete is scoped to one cache root, so counting
                # it here would promise bytes this row's delete never frees.
                if _hosts_artifacts(repo_id):
                    row_size += artifact_folder_bytes(repo_path)
                row = {
                    "repo_id": repo_id,
                    "size_bytes": row_size,
                    "cache_path": str(repo_info.repo_path),
                    "task": row_task,
                    "audio_type": row_audio_type,
                    "partial": partial,
                    "has_variant_state": has_variant_state,
                    # GGUF row-level transport is ambiguous, since variants may differ; per-variant detail lives on GgufVariantDetail.
                    "partial_transport": None,
                    "partial_resumable": False,
                }
                if row_audio_workflows is not None:
                    row["audio_workflows"] = row_audio_workflows
                last_modified = max(last_modified, (existing or {}).get("last_modified", 0.0))
                if last_modified > 0:
                    row["last_modified"] = last_modified
                row.update(
                    _cache_inventory_fields(
                        repo_id,
                        "gguf",
                        repo_path = repo_path,
                        snapshot_path = gguf_snapshot or snapshot_path,
                        active_hub_cache = active_hub_cache,
                        partial = bool(row["partial"]),
                        requires_variant = True,
                        payload_snapshots = gguf_payload_snapshots,
                        identity = gguf_identity,
                        gguf_snapshot = gguf_snapshot,
                        repo_info = repo_info,
                        hidden_infra = is_hidden_infra,
                        # Only the audio runtime serves these, standalone repos included (Yue2, MiniMax).
                        tts_only = row_task in _AUDIO_ONLY_GGUF_TASKS,
                    )
                )
                # refs/main can be stale; only multi-root repos need repo-wide resolution.
                repo_cache_roots.setdefault(key, set()).add(repo_path.parent)
                if _prefer_cache_row(row, existing):
                    seen_lower[key] = row
                elif last_modified > existing.get("last_modified", 0.0):
                    existing["last_modified"] = last_modified
            except Exception as e:
                repo_label = getattr(repo_info, "repo_id", "<unknown>")
                logger.warning("Skipping cached GGUF repo %s: %s", repo_label, scrub_paths(e))
                continue
    from hub.utils.gguf_sources import CHAT_GGUF_TASKS

    for key, row in seen_lower.items():
        if (
            len(repo_cache_roots.get(key, ())) > 1
            and not row["partial"]
            and row["task"] in CHAT_GGUF_TASKS
        ):
            row["load_id"] = row["repo_id"]
    rows = list(seen_lower.values())
    umbrella = next((row for row in rows if is_audio_cpp_repo_id(row["repo_id"])), None)
    if umbrella is not None:
        rows.extend(_umbrella_folder_rows(umbrella, cache_scans, active_hub_cache))
    return sorted(rows, key = lambda c: c["repo_id"])


def _umbrella_folder_rows(umbrella: dict, cache_scans, active_hub_cache) -> list[dict]:
    """One row per downloaded folder of the audio.cpp umbrella repo, so an Audio page can list its own
    models On Device. Flagged ``umbrella_folder``: the Model Hub keeps managing the repo as one row."""
    try:
        from core.inference import audio_cpp_models as acm

        active = Path(active_hub_cache).resolve(strict = False)
        repo_info = next(
            (
                repo
                for scan in cache_scans
                for repo in scan.repos
                if str(repo.repo_type) == "model"
                and is_audio_cpp_repo_id(repo.repo_id)
                and Path(repo.repo_path).parent.resolve(strict = False) == active
            ),
            None,
        )
        if repo_info is None:
            return []
        sizes: dict[str, int] = {}
        seen_blobs: set[str] = set()
        for rev in repo_info.revisions:
            for f in rev.files:
                try:
                    folder = Path(f.file_path).relative_to(rev.snapshot_path).parts[0]
                except (ValueError, IndexError):
                    continue
                blob = str(getattr(f, "blob_path", "") or f.file_path)
                if blob in seen_blobs:
                    continue
                seen_blobs.add(blob)
                sizes[folder.lower()] = sizes.get(folder.lower(), 0) + (f.size_on_disk or 0)
        rows: dict[str, dict] = {}
        for model in acm.downloaded_models():
            # A companion with no page of its own (the forced aligner) stays under the repo row.
            if not acm.is_umbrella_id(model.id) or not model.workflows or model.id.lower() in rows:
                continue
            row = {
                **umbrella,
                "repo_id": model.id,
                "load_id": model.id,
                "inventory_id": _local_inventory_id("cache", "gguf", model.id),
                "cache_path": str(repo_info.repo_path),
                "size_bytes": sizes.get(model.folder.lower(), 0),
                "task": model.hub_task,
                "audio_type": model.audio_type,
                "audio_workflows": list(model.workflows),
                "partial": False,
                "has_variant_state": False,
                "capabilities": {**umbrella["capabilities"], "can_chat": False},
                "umbrella_folder": True,
            }
            rows[model.id.lower()] = row
        return list(rows.values())
    except Exception as e:  # noqa: BLE001 - never hide the umbrella row itself
        logger.warning("Could not list audio.cpp folder rows: %s", scrub_paths(e))
        return []


class _CacheSourceChanged(RuntimeError):
    pass


def _scan_cached_inventory_snapshot(scanner, expected_epoch: int) -> list[dict]:
    from utils.hf_cache_settings import get_hf_cache_paths

    active_hub_cache = get_hf_cache_paths().hub_cache
    cache_scans = all_hf_cache_scans()
    if hf_cache_scan.hf_cache_scans_epoch() != expected_epoch:
        raise _CacheSourceChanged
    rows = scanner(cache_scans = cache_scans, active_hub_cache = active_hub_cache)
    # The walk itself takes seconds, so a delete or finished download landing during it supersedes these rows as surely as one landing before it: without this a repo deleted mid-scan is still listed in the response.
    if hf_cache_scan.hf_cache_scans_epoch() != expected_epoch:
        raise _CacheSourceChanged
    return rows


async def _shared_cached_inventory_scan(name: str, scanner) -> _CachedInventoryScan:
    for _attempt in range(_INVENTORY_SCAN_MAX_ATTEMPTS):
        epoch = hf_cache_scan.hf_cache_scans_epoch()
        try:
            rows = await hf_cache_scan.shared_scan(
                _cached_inventory_flights,
                (name, epoch),
                lambda expected_epoch = epoch: _inventory_scan_thread(
                    _scan_cached_inventory_snapshot, scanner, expected_epoch
                ),
            )
        except _CacheSourceChanged:
            continue
        _last_confirmed_inventory[name] = rows
        return _CachedInventoryScan(rows, True)
    # Invalidations are arriving faster than the walk completes, so answer with the last scan that confirmed rather than spin a full cache walk per epoch forever.
    logger.warning(
        "Cached %s inventory kept racing cache invalidations; serving the last confirmed scan",
        name,
    )
    return _CachedInventoryScan(_last_confirmed_inventory.get(name, []), False)


@in_scan_memo
async def list_cached_gguf_response(hf_token: Optional[str] = None):
    """List GGUF repos downloaded to HF cache, legacy Unsloth cache, and HF default cache."""
    try:
        scan = await _shared_cached_inventory_scan("gguf", _scan_cached_gguf)
        rows = (
            await asyncio.to_thread(_account_access().filter_model_rows, scan.rows)
            if _account_access().managed_account()
            else scan.rows
        )
        return {"cached": rows, "scan_confirmed": scan.confirmed}
    except Exception as e:
        from fastapi import HTTPException
        logger.error(
            "Error listing cached GGUF repos: %s",
            download_registry.scrub_secrets(str(e), hf_token = hf_token),
        )
        raise HTTPException(
            status_code = 500,
            detail = "Failed to read the local model cache.",
        ) from e


def _scan_cached_lora_adapters(
    *, cache_scans: Optional[list] = None, active_hub_cache: Optional[Path] = None
) -> list[dict]:
    """Adapter GGUFs in the HF caches, the newest copy of each. A download reaches its snapshot only once finished."""
    from utils.models.gguf_lora import is_adapter_gguf

    revisions = [
        (repo_info.repo_id, revision)
        for hf_cache in (all_hf_cache_scans() if cache_scans is None else cache_scans)
        for repo_info in hf_cache.repos
        if str(repo_info.repo_type) == "model"
        for revision in repo_info.revisions
    ]
    revisions.sort(
        key = lambda item: snapshot_selection_key(Path(item[1].snapshot_path)), reverse = True
    )
    adapters: dict[tuple[str, str], dict] = {}
    for repo_id, revision in revisions:
        for f in cached_repo_files(revision):
            filename = Path(f.file_path).relative_to(revision.snapshot_path).as_posix()
            key = (repo_id.lower(), filename)
            if (
                key not in adapters
                and _is_gguf_filename(filename)
                # Opening a cloud-only file would download it, model weights included.
                and file_contents_available_locally(f.file_path)
                and is_adapter_gguf(f.file_path)
            ):
                adapters[key] = {
                    "repo_id": repo_id,
                    "filename": filename,
                    "path": str(f.file_path),
                }
    return [adapters[key] for key in sorted(adapters)]


async def list_cached_lora_adapters_response():
    scan = await _shared_cached_inventory_scan("lora-adapters", _scan_cached_lora_adapters)
    return {"adapters": scan.rows}


class _CachedNonGgufPayload(NamedTuple):
    size_bytes: int
    has_runnable_weights: bool
    model_format: ModelFormat
    last_modified: float
    payload_snapshot: Optional[Path]
    payload_snapshots: frozenset[str]


# Keys mirror _classify_non_gguf_model_format's kwargs, so a revision classifies like the repo.
_PAYLOAD_FLAGS = (
    "has_config",
    "has_adapter_config",
    "has_adapter_weights",
    "has_safetensors",
    "has_transformers_safetensors",
    "has_checkpoint_weights",
)


def _newest_snapshot_dir(candidates) -> Optional[Path]:
    """Newest of *candidates*, or None when there are none. Ordered by ``snapshot_selection_key``, shared with ``latest_snapshot_dir`` and ``iter_hf_cache_snapshots`` so every consumer agrees; mtime alone left frozenset ties unbroken."""
    paths = [Path(candidate) for candidate in candidates]
    if not paths:
        return None
    best = max(paths, key = snapshot_selection_key)
    try:
        return best.resolve()
    except OSError:
        return best


def _resolved_snapshot_ids(candidates) -> frozenset[str]:
    """The same strings ``_newest_snapshot_dir`` would return, for membership."""
    resolved: set[str] = set()
    for candidate in candidates:
        path = Path(candidate)
        try:
            resolved.add(str(path.resolve()))
        except OSError:
            resolved.add(str(path))
    return frozenset(resolved)


def _repo_gguf_payload_snapshots(repo_info) -> tuple[Optional[Path], frozenset[str]]:
    """Snapshot dirs a GGUF load can actually use, plus the newest of them. Size sums quants over every revision but variant resolution reads only the ``load_id`` directory, so they must agree or an advertised quant resolves to nothing. Prefer a snapshot holding a whole quant (a mixed one counts; the lister trims to the completed subset), else any primary GGUF."""
    # Snapshot-relative: only the directory marks an ``MTP/`` drafter as a companion.
    with_gguf = [
        snapshot
        for revision in repo_info.revisions
        if (snapshot := getattr(revision, "snapshot_path", None)) is not None
        and any(
            _is_main_gguf_filename(_cached_repo_file_name(f)) for f in cached_repo_files(revision)
        )
    ]
    complete = [
        snapshot
        for snapshot in with_gguf
        if hf_cache_scan.snapshot_has_complete_variants(str(snapshot))
    ]
    usable = complete or with_gguf
    return _newest_snapshot_dir(usable), _resolved_snapshot_ids(usable)


def _repo_non_gguf_model_payload(repo_info) -> _CachedNonGgufPayload:
    all_weight_blobs: dict[str, tuple[int, float]] = {}
    adapter_blobs: dict[str, tuple[int, float]] = {}
    safetensors_blobs: dict[str, tuple[int, float]] = {}
    checkpoint_blobs: dict[str, tuple[int, float]] = {}
    repo_flags = dict.fromkeys(_PAYLOAD_FLAGS, False)
    revision_flags: list[tuple[Path, dict[str, bool]]] = []

    def _record_blob(
        target: dict[str, tuple[int, float]], file_obj, rev_id: str, file_name: str
    ) -> None:
        size = int(file_obj.size_on_disk or 0)
        key = _blob_key(file_obj, f"{rev_id}:{file_name}")
        value = (size, _blob_mtime(file_obj))
        target[key] = value
        all_weight_blobs[key] = value

    for revision in repo_info.revisions:
        rev_id = getattr(revision, "commit_hash", None) or str(id(revision))
        flags = dict.fromkeys(_PAYLOAD_FLAGS, False)
        for f in cached_repo_files(revision):
            file_name = str(f.file_name)
            lower = file_name.lower()
            name = lower.replace("\\", "/").rsplit("/", 1)[-1]
            if _is_gguf_filename(lower):
                continue
            if name in ("config.json", "adapter_config.json"):
                continue
            is_adapter = _is_adapter_weight_name(name)
            is_safetensors = (
                name.endswith(".safetensors")
                and not is_adapter
                # Trainer state is not the model, so it cannot classify a revision as one.
                and not _is_training_artefact_name(name)
            )
            is_checkpoint = _is_checkpoint_weight_name(name) and not _is_training_artefact_name(
                name
            )
            if is_adapter:
                flags["has_adapter_weights"] = True
                _record_blob(adapter_blobs, f, rev_id, file_name)
            if is_safetensors:
                flags["has_safetensors"] = True
                if _is_transformers_safetensors_weight_name(name):
                    flags["has_transformers_safetensors"] = True
                _record_blob(safetensors_blobs, f, rev_id, file_name)
            if is_checkpoint:
                flags["has_checkpoint_weights"] = True
                _record_blob(checkpoint_blobs, f, rev_id, file_name)
        snapshot = getattr(revision, "snapshot_path", None)
        if snapshot is not None:
            for config_name, key in (
                ("config.json", "has_config"),
                # model_index.json plays for a diffusers pipeline the role config.json plays for transformers: without it no pure pipeline snapshot could classify, and every cached diffusion base was force-flagged partial and dropped from On Device.
                ("model_index.json", "has_config"),
                # Modular Diffusers pipelines use this root manifest instead, and saved or custom modular snapshots may omit both.
                ("modular_model_index.json", "has_config"),
                ("adapter_config.json", "has_adapter_config"),
            ):
                try:
                    if (Path(snapshot) / config_name).is_file():
                        flags[key] = True
                except OSError:
                    continue
            if not flags["has_config"] and holds_mistral_release(snapshot):
                flags["has_config"] = True
            revision_flags.append((Path(snapshot), flags))
        for key, seen in flags.items():
            if seen:
                repo_flags[key] = True

    model_format = (
        _classify_non_gguf_model_format(**repo_flags, trusted_hf_cache_repo = True) or "unknown"
    )

    def _revisions_of(fmt: str) -> tuple[list, list]:
        # Weights pool across revisions, so the pinned snapshot must classify alone; trusted=False because from_pretrained needs the config in that one directory.
        snapshots = [
            snapshot
            for snapshot, flags in revision_flags
            if _classify_non_gguf_model_format(**flags, trusted_hf_cache_repo = False) == fmt
        ]
        return snapshots, [
            s for s in snapshots if hf_cache_scan.snapshot_holds_a_complete_payload(s, quants = False)
        ]

    payload_snapshots, complete = _revisions_of(model_format)
    if not complete:
        # The repo-wide flags are OR-ed across revisions, so they can name a format whose every revision is torn while another format has a whole one: an interrupted safetensors attempt must not hide a complete checkpoint.
        for candidate in ("safetensors", "checkpoint", "adapter"):
            if candidate == model_format:
                continue
            candidate_snapshots, candidate_complete = _revisions_of(candidate)
            if candidate_complete:
                model_format = candidate
                payload_snapshots, complete = candidate_snapshots, candidate_complete
                break

    newest = _newest_snapshot_dir(complete or payload_snapshots)
    repo_path = getattr(repo_info, "repo_path", None)
    pick = hf_cache_scan.main_or_newest_checkpoint(Path(repo_path), newest) if repo_path else newest
    if pick != newest and str(pick) not in _resolved_snapshot_ids(complete):
        pick = newest
    if model_format == "adapter":
        selected_blobs = adapter_blobs
    elif model_format == "safetensors":
        selected_blobs = safetensors_blobs
    elif model_format == "checkpoint":
        selected_blobs = checkpoint_blobs
    else:
        selected_blobs = all_weight_blobs
    return _CachedNonGgufPayload(
        size_bytes = sum(size for size, _mtime in selected_blobs.values()),
        has_runnable_weights = model_format != "unknown",
        model_format = model_format,
        last_modified = max((mtime for _size, mtime in selected_blobs.values()), default = 0.0),
        payload_snapshot = pick,
        payload_snapshots = _resolved_snapshot_ids(payload_snapshots),
    )


def _cached_model_snapshot_path(repo_path: Path) -> Optional[Path]:
    resolved = hf_cache_scan.resolve_hf_cache_realpath(repo_path)
    if not resolved:
        return None
    path = Path(resolved)
    return path if path.is_dir() else None


def _read_json_object(path: Path) -> dict:
    try:
        with open(path, "r", encoding = "utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _is_whisper_model_config(config: object) -> bool:
    if not isinstance(config, dict):
        return False
    model_type = config.get("model_type")
    if isinstance(model_type, str) and model_type.strip().lower() == "whisper":
        return True
    architectures = config.get("architectures")
    return isinstance(architectures, list) and any(
        isinstance(name, str) and name == "WhisperForConditionalGeneration"
        for name in architectures
    )


def _is_mlx_stt_model_config(config: object) -> bool:
    try:
        from core.inference.stt_mlx import is_mlx_stt_config
        return is_mlx_stt_config(config)
    except Exception:  # noqa: BLE001 -- a classification failure never hides a row
        return False


def _ships_custom_code(snapshot: Path) -> bool:
    try:
        from core.inference.stt_mlx import ships_custom_code
        return ships_custom_code(snapshot)
    except Exception:  # noqa: BLE001 -- unreadable: dictation refuses it at load anyway
        return True


# Snapshot READMEs are immutable blobs and yaml.safe_load is pure Python (ms per card), so the
# listing keeps the fields it reads per stat key. A file within the settle window is not kept: a
# coarse filesystem clock can give a rewrite identical timestamps (same rule as #16320).
_CARD_FIELDS: "OrderedDict[str, tuple[tuple, tuple]]" = OrderedDict()
_CARD_FIELDS_MAX = 4096
_CARD_FIELDS_SETTLE_NS = 2_000_000_000
_CARD_FIELDS_LOCK = threading.Lock()


def _stat_key(path: Path) -> Optional[tuple]:
    try:
        st = os.stat(path)
    except (OSError, ValueError):
        return None
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _clean_card_fields(card: dict) -> tuple:
    fields = []
    for name in ("pipeline_tag", "library_name"):
        value = card.get(name)
        if isinstance(value, str) and value.strip():
            fields.append((name, value.strip()))
    tags = card.get("tags")
    if isinstance(tags, list):
        clean_tags = [tag.strip() for tag in tags if isinstance(tag, str) and tag.strip()]
        if clean_tags:
            fields.append(("tags", tuple(clean_tags)))
    return tuple(fields)


def _model_card_fields(path: Path) -> dict:
    key = _stat_key(path)
    cache_id = str(path)
    if key is not None:
        with _CARD_FIELDS_LOCK:
            entry = _CARD_FIELDS.get(cache_id)
            if entry is not None and entry[0] == key:
                _CARD_FIELDS.move_to_end(cache_id)
                return _fields_dict(entry[1])
    fields = _clean_card_fields(_read_model_card_frontmatter(path))
    if (
        key is not None
        and time.time_ns() - max(key[3], key[4]) > _CARD_FIELDS_SETTLE_NS
        and _stat_key(path) == key
    ):
        with _CARD_FIELDS_LOCK:
            _CARD_FIELDS[cache_id] = (key, fields)
            _CARD_FIELDS.move_to_end(cache_id)
            while len(_CARD_FIELDS) > _CARD_FIELDS_MAX:
                _CARD_FIELDS.popitem(last = False)
    return _fields_dict(fields)


def _fields_dict(fields: tuple) -> dict:
    return {name: list(value) if name == "tags" else value for name, value in fields}


# A card's front matter sits at its top; the README itself is the publisher's and can be any size.
_CARD_READ_MAX_BYTES = 2 * 1024 * 1024


def _read_model_card_frontmatter(path: Path) -> dict:
    try:
        with open(path, "rb") as handle:
            raw = handle.read(_CARD_READ_MAX_BYTES + 1)
        if len(raw) > _CARD_READ_MAX_BYTES:
            # Whole lines only, so a cut multibyte character cannot fail the decode.
            raw = raw[: raw.rfind(b"\n", 0, _CARD_READ_MAX_BYTES) + 1]
        text = raw.decode("utf-8")
    except Exception:
        return {}
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}
    body: list[str] = []
    for line in lines[1:]:
        if line.strip() == "---":
            break
        body.append(line)
    if not body:
        return {}
    try:
        import yaml
        data = yaml.safe_load("\n".join(body)) or {}
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _cached_model_local_metadata(repo_path: Path, snapshot: Optional[Path] = None) -> dict:
    if snapshot is None:
        snapshot = _cached_model_snapshot_path(repo_path)
    if snapshot is None:
        return {}

    result: dict = {}
    config = _read_json_object(snapshot / "config.json")
    if has_lfm3_codec(snapshot, config.get("model_type")):
        # A secondary workflow, never a speech-only task: keep the checkpoint in Chat.
        result["audio_type"] = "audio_vlm"
        result["audio_workflows"] = ["speak"]
    if _is_whisper_model_config(config):
        result["_hidden_stt"] = True
    elif _is_mlx_stt_model_config(config) and not _ships_custom_code(snapshot):
        result["_hidden_stt"] = True
        result["_mlx_stt"] = True
    tts_audio_type = detect_local_tts_audio_type(snapshot)
    if tts_audio_type is not None:
        result["_tts_audio_type"] = tts_audio_type
    quant_method = (
        config.get("quantization_config", {}).get("quant_method")
        if isinstance(config.get("quantization_config"), dict)
        else None
    )
    if isinstance(quant_method, str) and quant_method.strip():
        result["quant_method"] = quant_method.strip()

    result.update(_model_card_fields(snapshot / "README.md"))
    return result


def _scan_cached_models(
    *, cache_scans: Optional[list] = None, active_hub_cache: Optional[Path] = None
) -> list[dict]:
    """Synchronous HF-cache disk walk for non-GGUF model repos; runs in a worker thread."""
    if cache_scans is None:
        cache_scans = all_hf_cache_scans()
    if active_hub_cache is None:
        from utils.hf_cache_settings import get_hf_cache_paths
        active_hub_cache = get_hf_cache_paths().hub_cache
    try:
        variant_states = download_manifest.build_variant_state_index(
            _variant_state_repositories(cache_scans),
            active_hub_cache = active_hub_cache,
        )
    except Exception as e:
        logger.warning("Could not build shared cached-model state index: %s", scrub_paths(e))
        variant_states = None

    seen_lower: dict[str, dict] = {}
    # Across EVERY root: the GGUF can sit in one cache root and its mirror's diffusers folders in the other.
    artifact_gguf_keys = _artifact_gguf_repo_ids(cache_scans)
    inspected = 0
    skipped_gguf = 0
    skipped_no_weights = 0
    for hf_cache in cache_scans:
        for repo_info in hf_cache.repos:
            inspected += 1
            try:
                if str(repo_info.repo_type) != "model":
                    continue
                repo_id = repo_info.repo_id
                repo_path = Path(repo_info.repo_path)
                snapshot_path = _cached_model_snapshot_path(repo_path)
                is_hidden_infra = _is_hidden_infra_repo(
                    repo_id,
                    str(repo_path),
                    str(snapshot_path) if snapshot_path is not None else None,
                )
                is_curated_stt = is_curated_stt_repo_id(repo_id) or is_audio_cpp_repo_id(repo_id)
                snapshot_metadata = _cached_model_local_metadata(repo_path, snapshot_path)
                is_whisper_stt = bool(snapshot_metadata.get("_hidden_stt"))
                if (
                    is_hidden_infra
                    and not is_curated_stt
                    and not is_whisper_stt
                    and not is_decision_api_model(repo_id)
                    and not is_selected_embedder(repo_id)
                ):
                    continue
                has_main_gguf = _repo_has_gguf_files(repo_info)
                payload = _repo_non_gguf_model_payload(repo_info)
                if payload.size_bytes == 0:
                    if has_main_gguf:
                        skipped_gguf += 1
                    continue
                if not payload.has_runnable_weights:
                    skipped_no_weights += 1
                    continue
                # Base folders in a GGUF repo count toward its GGUF row; a second row's delete would
                # wipe quants.
                any_root_gguf = has_main_gguf or repo_id.lower() in artifact_gguf_keys
                if has_main_gguf and _hosts_artifacts(repo_id):
                    skipped_gguf += 1
                    continue
                # Holds only the companion folders for a GGUF in another root; own row, scoped
                # delete, never a pipeline or single-file pick.
                cross_root_folders = any_root_gguf and _hosts_artifacts(repo_id)
                # The FP8 artifact mirror (unsloth/Qwen-Image-2.1-Turbo-FP8): its folders are what a pick of the BASE
                # fetches, and a pipeline pick of the repo itself is refused, so the row stays the root checkpoint row
                # released builds listed.
                artifact_checkpoint = not any_root_gguf and _hosts_artifacts(repo_id)
                identity = _resolve_load_identity(
                    repo_id,
                    repo_path = repo_path,
                    snapshot_path = payload.payload_snapshot or snapshot_path,
                    active_hub_cache = active_hub_cache,
                    payload_snapshots = payload.payload_snapshots,
                )
                load_snapshot = identity.load_snapshot
                # Unless the whole base pipeline is cached: then the row is that base pick, listed and loaded by the base id.
                base_pipeline = (
                    artifact_checkpoint
                    and hf_cache_scan.snapshot_has_pipeline_index(load_snapshot)
                    and not hf_cache_scan.snapshot_pipeline_missing_denoiser(load_snapshot)
                )
                cached_id = repo_id
                if base_pipeline:
                    from core.inference.diffusion_families import canonical_base

                    artifact_checkpoint = False
                    repo_id = canonical_base(cached_id)
                    if identity.load_id == cached_id:
                        identity = identity._replace(load_id = repo_id)
                key = repo_id.lower()
                existing = seen_lower.get(key)
                local_metadata = (
                    snapshot_metadata
                    if load_snapshot == snapshot_path
                    else _cached_model_local_metadata(repo_path, load_snapshot)
                )
                is_whisper_stt = local_metadata.pop("_hidden_stt", False)
                is_mlx_stt = local_metadata.pop("_mlx_stt", False)
                tts_audio_type = local_metadata.pop("_tts_audio_type", None)
                # Scoped to the row's snapshot, so an incomplete newer revision cannot flip can_chat.
                download_partial = hf_cache_scan.is_snapshot_partial(
                    "model",
                    cached_id,
                    repo_path,
                    snapshot_dir = load_snapshot,
                    variant_state = (
                        variant_states.for_repo(
                            "model",
                            cached_id,
                            hub_cache = repo_path.parent,
                        )
                        if variant_states is not None
                        else None
                    ),
                )
                # A companion-only prefetch passes the download check yet cannot from_pretrained, so mark it partial.
                companion_only = (
                    # An artifact mirror with no root checkpoint cached holds only the folders a GGUF borrowed.
                    (not artifact_checkpoint or not _holds_root_checkpoint(repo_info))
                    and hf_cache_scan.snapshot_pipeline_missing_denoiser(load_snapshot)
                    # A cached Fast FP8/INT8 checkpoint supplies the denoiser, but only for a load by repo id:
                    # a snapshot path (a secondary cache) is validated as a local pipeline and refused.
                    and not (identity.load_id == cached_id and _prequant_stands_in(cached_id))
                ) or hf_cache_scan.snapshot_is_encoder_companion(
                    cached_id, repo_path, load_snapshot
                )
                snapshot_partial = download_partial or companion_only
                # Flags are OR-ed over revisions, so no payload snapshot means no directory serves the row and it would reach for the Hub.
                if not payload.payload_snapshots:
                    snapshot_partial = True
                from hub.utils.mlx_variants import (
                    folder_only_precision_folders,
                    preferred_precision_folder,
                )

                # MLX precision folders and no root checkpoint load through a folder, as GGUF quants.
                folders = folder_only_precision_folders(cached_id, repo_path)
                precision_folder = None
                if folders is not None:
                    precision_folder = folders.get(preferred_precision_folder(folders))
                    snapshot_partial = precision_folder is None
                    if precision_folder is not None:
                        config = _read_json_object(precision_folder / "config.json")
                        if has_lfm3_codec(precision_folder, config.get("model_type")):
                            local_metadata.update(audio_type = "audio_vlm", audio_workflows = ["speak"])
                try:
                    from core.inference.native_audio import native_audio_type_from_local_path
                    native_audio_type = native_audio_type_from_local_path(str(load_snapshot or ""))
                except Exception:
                    native_audio_type = None
                audio_type = native_audio_type or tts_audio_type
                is_output_audio = audio_type is not None
                row_task = (
                    "automatic-speech-recognition"
                    if is_whisper_stt
                    else (
                        "text-to-speech"
                        # The probe answers for a repo whose card says nothing, so the Audio page, which selects by task, still lists it.
                        if is_output_audio or local_metadata.get("pipeline_tag") == "text-to-speech"
                        else _cached_row_task(repo_info, gguf = False, selected = load_snapshot)
                    )
                )
                if is_mlx_stt:
                    # The Transcribe picker admits non-Whisper speech rows by this name, on a Mac only.
                    local_metadata["pipeline_tag"] = "automatic-speech-recognition"
                    local_metadata["library_name"] = "mlx-audio"
                elif is_whisper_stt:
                    local_metadata["pipeline_tag"] = "automatic-speech-recognition"
                    local_metadata["library_name"] = "transformers"
                    tags = list(local_metadata.get("tags", []))
                    if not any(tag.lower() == "whisper" for tag in tags):
                        tags.append("whisper")
                    local_metadata["tags"] = tags
                pipeline_artifact_kind = (
                    None
                    if artifact_checkpoint
                    else _diffusers_pipeline_artifact_kind(load_snapshot)
                )
                row = {
                    "repo_id": repo_id,
                    "size_bytes": payload.size_bytes,
                    "cache_path": str(repo_info.repo_path),
                    "artifact_kind": pipeline_artifact_kind or "unknown",
                    "task": row_task,
                    "audio_type": audio_type,
                    "partial": snapshot_partial,
                    # Still partial so no picker loads it, but the Hub must not offer "Continue": that pulls the denoiser a GGUF replaces.
                    "companion_prefetch": (
                        companion_only
                        and not download_partial
                        # Some denoiser shards on disk is a torn download, which must stay downloadable.
                        and not hf_cache_scan.snapshot_denoiser_has_weights(load_snapshot)
                    ),
                    "partial_transport": (
                        hf_cache_scan.partial_transport_for(
                            "model",
                            cached_id,
                            repo_cache_dir = repo_path,
                        )
                        # Only a genuine download partial has a transport; a companion-only snapshot arrived intact and has no Resume story.
                        if download_partial
                        else None
                    ),
                    "partial_resumable": (
                        hf_cache_scan.partial_resume_available(
                            "model",
                            cached_id,
                            repo_cache_dir = repo_path,
                        )
                        if download_partial
                        else False
                    ),
                    # Diffusion repos with no pipeline index load only via from_single_file, so the task pickers must not offer them as pipeline loads.
                    "single_file": bool(
                        row_task is not None
                        and (
                            artifact_checkpoint
                            or not hf_cache_scan.snapshot_has_pipeline_index(load_snapshot)
                        )
                    ),
                    # Listed so tens of GB of companion weights stay visible and deletable, but flagged so no picker offers a denoiser-less repo as a load.
                    "companion": cross_root_folders
                    or _cached_row_companion(cached_id, load_snapshot),
                    "diffusers": _cached_row_is_diffusers(repo_info, load_snapshot),
                    **local_metadata,
                }
                last_modified = max(
                    payload.last_modified,
                    (existing or {}).get("last_modified", 0.0),
                )
                if last_modified > 0:
                    row["last_modified"] = last_modified
                row.update(
                    _cache_inventory_fields(
                        repo_id,
                        payload.model_format,
                        identity = identity,
                        partial = bool(row["partial"]),
                        hidden_infra = is_hidden_infra,
                        companion = bool(row["companion"]),
                        stt_only = bool(is_whisper_stt),
                        tts_only = is_output_audio,
                        requires_variant = precision_folder is not None,
                        precision_folder = precision_folder,
                    )
                )
                # Another cache's folder loads by its path; a bare id resolves in the active cache first.
                if precision_folder is not None and not row["active_cache"]:
                    row["load_id"] = str(precision_folder)
                # Pin the immutable snapshot, not the bare id: refs/main can move after this structural scan.
                if row_task is None and pipeline_artifact_kind is not None:
                    row["load_id"] = str(load_snapshot)
                # Native backend selection reads the load identity itself, so a custom native fork addressed only by repo id is indistinguishable from an ordinary LLM.
                if native_audio_type and load_snapshot is not None:
                    row["load_id"] = str(load_snapshot)
                if _prefer_cache_row(row, existing):
                    seen_lower[key] = row
                elif last_modified > existing.get("last_modified", 0.0):
                    existing["last_modified"] = last_modified
            except Exception as e:
                repo_label = getattr(repo_info, "repo_id", "<unknown>")
                logger.warning("Skipping cached model repo %s: %s", repo_label, scrub_paths(e))
                continue
    cached = sorted(seen_lower.values(), key = lambda c: c["repo_id"])
    logger.info(
        "Cached model scan: inspected=%d skipped_gguf=%d skipped_no_weights=%d returned=%d",
        inspected,
        skipped_gguf,
        skipped_no_weights,
        len(cached),
    )
    return cached


def _holds_root_checkpoint(repo_info) -> bool:
    try:
        from hub.utils import companion_assets
        return companion_assets.repo_holds_denoiser(repo_info, folders = False)
    except Exception:  # noqa: BLE001 -- unknown keeps the row the checkpoint row it was before
        return True


def _with_shared_by(rows: list[dict]) -> list[dict]:
    if not any(row.get("companion_prefetch") for row in rows):
        return rows
    from hub.services.models import companion_cleanup

    index = companion_cleanup.shared_by_index()
    return [
        {**row, "shared_by": companion_cleanup.shared_by_for(index, row.get("repo_id"))}
        if row.get("companion_prefetch")
        else row
        for row in rows
    ]


@in_scan_memo
async def list_cached_models_response(hf_token: Optional[str] = None):
    """List non-GGUF model repos downloaded to HF cache, legacy Unsloth cache, and HF default cache."""
    try:
        scan = await _shared_cached_inventory_scan("models", _scan_cached_models)
        rows = (
            await asyncio.to_thread(_account_access().filter_model_rows, scan.rows)
            if _account_access().managed_account()
            else scan.rows
        )
        rows = await asyncio.to_thread(_with_shared_by, rows)
        return {"cached": rows, "scan_confirmed": scan.confirmed}
    except Exception as e:
        from fastapi import HTTPException
        logger.error(
            "Error listing cached models: %s",
            download_registry.scrub_secrets(str(e), hf_token = hf_token),
        )
        raise HTTPException(
            status_code = 500,
            detail = "Failed to read the local model cache.",
        ) from e


def artifact_folder_bytes(*repo_paths: Path) -> int:
    """Bytes of every non-GGUF file under the repo's snapshots, in every cache root given: the diffusers folders an
    artifact mirror (``mirror_hosts_artifacts``) holds beside its quants, which only its GGUF row lists. Counted by
    the physical blob each snapshot entry resolves to, as ``repo_unique_size_bytes`` does: a whole-repo delete frees
    every revision's blob once, so a file changed under the same name counts twice and one blob behind several paths
    once. Never raises."""
    seen: dict[object, int] = {}
    for repo_path in repo_paths:
        snapshots = Path(repo_path) / "snapshots"
        try:
            for path in snapshots.rglob("*"):
                if path.name.lower().endswith(".gguf") or not path.is_file():
                    continue
                st = path.stat()
                # No inode on this filesystem: the resolved blob path, as _blob_key does.
                key = (st.st_dev, st.st_ino) if st.st_ino else str(path.resolve())
                seen[key] = st.st_size
        except (OSError, ValueError):
            continue
    return sum(seen.values())


def artifact_mirror_delete_id(repo_id: str, cache_path: Optional[str]) -> Optional[str]:
    """Quant-free artifact mirror copy listed under base *repo_id*, else None."""
    try:
        from core.inference.diffusion_families import mirror_repo

        mirror = mirror_repo(repo_id)
        if not mirror or not _hosts_artifacts(mirror):
            return None
        target = None
        if cache_path:
            name = f"models--{mirror.replace('/', '--')}".lower()
            path = Path(cache_path).expanduser().resolve(strict = False)
            target = next((p for p in (path, *path.parents) if p.name.lower() == name), None)
            if target is None:
                return None
        copies = []
        for hf_cache in all_hf_cache_scans():
            for repo in getattr(hf_cache, "repos", ()) or ():
                if str(repo.repo_type) != "model":
                    continue
                if target is None and repo.repo_id.lower() == repo_id.lower():
                    return None
                if repo.repo_id.lower() == mirror.lower() and (
                    target is None or Path(repo.repo_path).resolve(strict = False) == target
                ):
                    copies.append(repo)
        if not copies or any(_repo_has_gguf_files(repo) for repo in copies):
            return None
        return copies[0].repo_id
    except Exception:  # noqa: BLE001
        return None


def _artifact_gguf_repo_ids(cache_scans) -> set[str]:
    """Lowercased ids of artifact mirrors with a main GGUF in ANY cache root."""
    found: set[str] = set()
    for hf_cache in cache_scans or ():
        for repo in getattr(hf_cache, "repos", ()) or ():
            try:
                if (
                    str(repo.repo_type) == "model"
                    and _hosts_artifacts(repo.repo_id)
                    and _repo_has_gguf_files(repo)
                ):
                    found.add(repo.repo_id.lower())
            except Exception:  # noqa: BLE001
                continue
    return found


def _hosts_artifacts(repo_id: str) -> bool:
    """``mirror_hosts_artifacts``, False when the family tables are unavailable."""
    try:
        from core.inference.diffusion_families import mirror_hosts_artifacts
        return mirror_hosts_artifacts(repo_id)
    except Exception:  # noqa: BLE001 -- no table means no artifact mirrors
        return False
