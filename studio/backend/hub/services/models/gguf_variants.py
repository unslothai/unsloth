# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

from hub.services.models import account_access

import asyncio
import contextlib
import contextvars
import functools
import hashlib
import json
import os
import re
import threading
import time
import weakref
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, NamedTuple, Optional

if TYPE_CHECKING:
    from core.inference.audio_cpp_models import AudioCppModel

from fastapi import HTTPException
from loggers import get_logger

from core.inference.engram_tables import (
    ENGRAM_FOLDER,
    cached_engram_tables,
    cached_table_files,
    cached_table_path,
    engram_table_precision,
    engram_tables,
    remember_listing,
    remembered_listing,
    standalone_table_cached,
)
from hub.schemas.inventory import (
    CheckpointUpdateResponse,
    EngramTableDetail,
    GgufVariantDetail,
    GgufVariantsResponse,
)
from hub.utils import download_manifest
from hub.utils import download_registry
from hub.utils import inventory_scan as hf_cache_scan
from hub.utils.gguf_header_delta import delta_enabled
from hub.utils.hf_errors import hf_error_status, modelscope_missing
from hub.utils.shared_files import shared_expected_files
from hub.utils.snapshot_reuse import repo_cache_dir as snapshot_repo_dir
from hub.utils.hf_tokens import cached_read_refused as hub_cached_read_refused
from hub.utils.hf_tokens import call_with_anonymous_retry
from hub.utils.hf_cache_state import (
    cached_repo_ref_for_path,
    incomplete_blob_hash,
    iter_destructive_repo_cache_dirs,
    repo_cache_dir_name,
)
from hub.utils.gguf import (
    HUB_MODEL_INFO_SINK,
    GgufVariantInfo,
    extract_quant_label,
    gguf_variant_family,
    gguf_variant_key,
    hub_model_info_from_token,
    iter_hf_cache_snapshots,
    is_big_endian_gguf_path,
    is_ideogram4_unconditional_gguf,
    list_empty_gguf_variant_dirs,
    list_gguf_variants,
    list_local_gguf_variants,
    list_partial_gguf_variants_from_state,
    default_gguf_scope,
    pick_best_gguf,
    merge_sibling_snapshot_variants,
    select_gguf_cache_snapshot,
)
from hub.utils.paths import (
    is_local_path,
    is_valid_repo_id as _is_valid_repo_id,
)

# Use the loader's path normalizer: the hub's disagrees on WSL about what the load opens.
from utils.paths import normalize_path as _loader_normalize_path
from utils.paths import is_unfinished_hf_local_dir
from utils.gguf_names import h3_partition
from utils.hidden_models import is_audio_cpp_repo_id
from utils.utils import hf_env_offline
from utils.scan_memo import in_scan_memo
from hub.services.models.common import (
    _STRATA_PLE_FILENAMES,
    _has_strata_ple_header,
    _is_imatrix_filename,
    _is_mmproj_filename,
    _is_mtp_drafter_path,
    _iter_gguf_paths,
)
from hub.utils.gguf_alternates import repo_alternate_blobs
from hub.utils.gguf_plan import (
    GgufVariantPlan as _GgufVariantRequirement,
    build_gguf_variant_plans,
    is_main_gguf_variant_path,
    plan_from_expected_files,
    precision_folder_plans,
    separate_drafter_kinds,
    sibling_sha256,
)
from utils.paths.path_utils import file_contents_available_locally, is_appledouble_metadata

logger = get_logger(__name__)

_VARIANT_HASH_CACHE: "OrderedDict[tuple[str, str, str, bool], tuple[frozenset[str], float]]" = (
    OrderedDict()
)
_VARIANT_REQUIREMENT_CACHE: "OrderedDict[tuple[str, str, str], tuple[_GgufVariantRequirement, float]]" = OrderedDict()
_VARIANT_REQUIREMENT_NEG_CACHE: "OrderedDict[tuple[str, str], float]" = OrderedDict()
_VARIANT_HASH_MAX = 512
# Keyed by immutable commit, so successes are kept; failures retry after the negative TTL.
_SNAPSHOT_FILE_HASHES: "OrderedDict[tuple[str, str, str], tuple[dict[str, str], Optional[float]]]" = OrderedDict()
_VARIANT_HASH_POS_TTL = 60.0
_VARIANT_REQUIREMENT_POS_TTL = 60.0
_VARIANT_REQUIREMENT_NEG_TTL = 60.0
_GGUF_METADATA_TIMEOUT_SECONDS = 5.0
_VARIANT_HASH_LOCK = threading.Lock()
_HF_UPSTREAM_SIBLINGS: "OrderedDict[tuple[str, str], tuple[Optional[list], float]]" = OrderedDict()
_HF_UPDATE_POS_TTL = 300.0
_HF_UPDATE_NEG_TTL = 120.0
_HF_UPDATE_TIMEOUT_SECONDS = 3.0
_HF_UPDATE_COOLDOWNS: dict[str, float] = {}


class VariantIncompleteDeleteResult(NamedTuple):
    deleted: int
    unresolved: bool


def _variant_hash_cache_key(
    repo_id: str, variant: str, hf_token: Optional[str]
) -> tuple[str, str, str]:
    return (
        repo_id.lower(),
        variant.lower(),
        hf_cache_scan.token_fingerprint(hf_token),
    )


def _variant_blob_hash_cache_key(
    repo_id: str, variant: str, hf_token: Optional[str], include_companions: bool
) -> tuple[str, str, str, bool]:
    base = _variant_hash_cache_key(repo_id, variant, hf_token)
    return (*base, include_companions)


def _variant_repo_cache_key(repo_id: str, hf_token: Optional[str]) -> tuple[str, str]:
    return (repo_id.lower(), hf_cache_scan.token_fingerprint(hf_token))


def _variant_requirement_neg_cache_active(key: tuple[str, str]) -> bool:
    with _VARIANT_HASH_LOCK:
        cached_at = _VARIANT_REQUIREMENT_NEG_CACHE.get(key)
        if cached_at is None:
            return False
        if (time.monotonic() - cached_at) < _VARIANT_REQUIREMENT_NEG_TTL:
            _VARIANT_REQUIREMENT_NEG_CACHE.move_to_end(key)
            return True
        _VARIANT_REQUIREMENT_NEG_CACHE.pop(key, None)
        return False


def _variant_requirement_neg_cache_set(key: tuple[str, str]) -> None:
    with _VARIANT_HASH_LOCK:
        _VARIANT_REQUIREMENT_NEG_CACHE[key] = time.monotonic()
        _VARIANT_REQUIREMENT_NEG_CACHE.move_to_end(key)
        while len(_VARIANT_REQUIREMENT_NEG_CACHE) > _VARIANT_HASH_MAX:
            _VARIANT_REQUIREMENT_NEG_CACHE.popitem(last = False)


def _variant_requirement_neg_cache_clear(key: tuple[str, str]) -> None:
    with _VARIANT_HASH_LOCK:
        _VARIANT_REQUIREMENT_NEG_CACHE.pop(key, None)


def _variant_hash_cache_get(key: tuple[str, str, str, bool]) -> Optional[frozenset[str]]:
    with _VARIANT_HASH_LOCK:
        cached = _VARIANT_HASH_CACHE.get(key)
        if cached is None:
            return None
        hashes, ts = cached
        if (time.monotonic() - ts) >= _VARIANT_HASH_POS_TTL:
            _VARIANT_HASH_CACHE.pop(key, None)
            return None
        _VARIANT_HASH_CACHE.move_to_end(key)
        return hashes


def _variant_hash_cache_set(key: tuple[str, str, str, bool], hashes: frozenset[str]) -> None:
    with _VARIANT_HASH_LOCK:
        _VARIANT_HASH_CACHE[key] = (hashes, time.monotonic())
        _VARIANT_HASH_CACHE.move_to_end(key)
        while len(_VARIANT_HASH_CACHE) > _VARIANT_HASH_MAX:
            _VARIANT_HASH_CACHE.popitem(last = False)


def _variant_requirement_cache_get(key: tuple[str, str, str]) -> Optional[_GgufVariantRequirement]:
    with _VARIANT_HASH_LOCK:
        cached = _VARIANT_REQUIREMENT_CACHE.get(key)
        if cached is None:
            return None
        requirement, ts = cached
        if (time.monotonic() - ts) >= _VARIANT_REQUIREMENT_POS_TTL:
            _VARIANT_REQUIREMENT_CACHE.pop(key, None)
            return None
        _VARIANT_REQUIREMENT_CACHE.move_to_end(key)
        return requirement


def _variant_requirement_cache_set_many(
    repo_id: str, hf_token: Optional[str], requirements: dict[str, _GgufVariantRequirement]
) -> None:
    global _VARIANT_REQUIREMENT_FORGOTTEN
    with _VARIANT_HASH_LOCK:
        now = time.monotonic()
        for quant, requirement in requirements.items():
            key = _variant_hash_cache_key(repo_id, quant, hf_token)
            _VARIANT_REQUIREMENT_CACHE[key] = (requirement, now)
            _VARIANT_REQUIREMENT_CACHE.move_to_end(key)
            known = key[:2]
            _VARIANT_REQUIREMENT_LAST_KNOWN[known] = requirement
            _VARIANT_REQUIREMENT_LAST_KNOWN.move_to_end(known)
        while len(_VARIANT_REQUIREMENT_CACHE) > _VARIANT_HASH_MAX:
            _VARIANT_REQUIREMENT_CACHE.popitem(last = False)
        while len(_VARIANT_REQUIREMENT_LAST_KNOWN) > _VARIANT_REQUIREMENT_LAST_KNOWN_MAX:
            _VARIANT_REQUIREMENT_LAST_KNOWN.popitem(last = False)
            _VARIANT_REQUIREMENT_FORGOTTEN = True


# Kept past TTL so expired entries never read as nothing required; not keyed by credential.
_VARIANT_REQUIREMENT_LAST_KNOWN: "OrderedDict[tuple[str, str], _GgufVariantRequirement]" = (
    OrderedDict()
)
# After any eviction an absent entry may be a forgotten companion.
_VARIANT_REQUIREMENT_LAST_KNOWN_MAX = 65536
_VARIANT_REQUIREMENT_FORGOTTEN = False


def _llama_loads_engram_tables() -> Optional[bool]:
    try:
        from core.inference.llama_cpp import LlamaCppBackend
        caps = LlamaCppBackend.probe_server_capabilities()
    except Exception:  # noqa: BLE001 -- an unprobed build is unknown, not unsupported
        return None
    if not caps.get("found") or not caps.get("help_probe_ok"):
        return None
    return bool(caps.get("supports_ple"))


def _all_shards_cached(repo_id: str, filename: Optional[str], pinned_to: Optional[str]) -> bool:
    from core.inference.engram_tables import repo_snapshots
    from hub.utils.gguf_lookup_tables import shard_names

    if not filename:
        return False
    names = shard_names(filename)
    pinned = Path(pinned_to) if pinned_to else None
    snapshots = [pinned] if pinned is not None and pinned.is_dir() else repo_snapshots(repo_id)
    return any(
        all(snapshot.joinpath(*name.split("/")).is_file() for name in names)
        for snapshot in snapshots
    )


def _hub_snapshot_of(path: str) -> Optional[tuple[str, Path]]:
    """(repo, snapshot folder) of a path inside a Hub cache; managed accounts may lack access to the repo."""
    from core.inference.llama_cpp import _snapshot_dir_of
    from core.inference.model_ids import hf_cache_repo_id

    if account_access.managed_account() or not is_local_path(path):
        return None
    local = _loader_normalize_path(path)
    repo_id, snapshot = hf_cache_repo_id(local), _snapshot_dir_of(os.path.join(local, "_"))
    if snapshot is None or not repo_id or not _is_valid_repo_id(repo_id):
        return None
    return repo_id, snapshot


def _bundled_precisions(folder: Path, variants: list, tables: list) -> dict[str, str]:
    """Quant -> precision of the table held in this folder; another revision may bundle another."""
    from core.inference.engram_tables import bundled_table, single_file_bundled_table
    from hub.utils.gguf_lookup_tables import local_lookup_info, shard_names

    found = {}
    for v in variants:
        paths = [folder.joinpath(*name.split("/")) for name in shard_names(v.filename or "")]
        held = [(str(p), p.stat().st_size) for p in paths if p.is_file()]
        if len(paths) > 1:
            table = (bundled_table(held, tables) or (None, None))[1]
        else:
            table = held and single_file_bundled_table(local_lookup_info(held[0][0])[1], tables)
        if table:
            found[(v.quant or "").lower()] = table.precision
    return found


def _tables_to_copy(repo_id: str, hub_cache: Optional[Path]) -> set[tuple[int, str]]:
    """Size and precision of the Engram tables from which a download into this cache makes a quant's own."""
    from utils.hf_cache_settings import get_hf_cache_paths

    tables = set()
    root = hub_cache or get_hf_cache_paths().hub_cache
    for path, precision in cached_table_files(snapshot_repo_dir("model", repo_id, root)).items():
        with contextlib.suppress(OSError):
            tables.add((path.stat().st_size, precision))
    return tables


def _with_remembered_engram(
    repo_id: str,
    response: GgufVariantsResponse,
    pinned_to: Optional[str] = None,
) -> GgufVariantsResponse:
    """Answers without the Hub name no Engram tables; fill them from the last Hub answer."""
    if response.engram_tables or not response.variants:
        return response
    path = repo_id if is_local_path(repo_id) else None
    if path is not None:
        repo_id, pinned_to = _hub_snapshot_of(path) or ("", None)
    if not _is_valid_repo_id(repo_id):
        return response
    remembered = remembered_listing(repo_id)
    if remembered is None:
        return response
    tables, own_by_quant = remembered
    if path is not None:
        from core.inference.llama_cpp import _cached_engram_table

        near = str(pinned_to / ENGRAM_FOLDER)
        # File names are relative to the opened folder, which may be one quant's.
        opened = Path(_loader_normalize_path(path)).expanduser()
        pinned_to = opened.parent if opened.is_file() else opened
        own_by_quant = own_by_quant | _bundled_precisions(pinned_to, response.variants, tables)
        cached = {t.precision: _cached_engram_table(repo_id, t, near) is not None for t in tables}
    else:
        cached = {t.precision: cached_table_path(repo_id, t) is not None for t in tables}
    # Without the Hub only a cached table or a quant's own one can load.
    on_disk = {(v.quant or "").lower() for v in response.variants if v.downloaded or v.partial}
    owns = {own_by_quant.get(q) for q in on_disk}
    tables = [t for t in tables if cached[t.precision] or t.precision in owns]
    variants = []
    for v in response.variants:
        own = own_by_quant.get((v.quant or "").lower())
        if own is None or v.engram_precision or (v.quant or "").lower() not in on_disk:
            variants.append(v)
            continue
        ready = [p for p, hit in cached.items() if hit and p != own] if v.downloaded else []
        if v.downloaded and _all_shards_cached(repo_id, v.filename, pinned_to):
            ready.insert(0, own)
        variants.append(v.model_copy(update = {"engram_precision": own, "engram_ready": ready}))
    return response.model_copy(
        update = {
            "variants": variants,
            "engram_tables": [
                EngramTableDetail(
                    precision = t.precision,
                    filename = t.filename,
                    size_bytes = t.size_bytes,
                    downloaded = cached[t.precision],
                    deletable = path is None and standalone_table_cached(repo_id, t.precision),
                )
                for t in tables
            ],
        }
    )


def _variant_requirement_last_known(key: tuple[str, ...]) -> Optional[_GgufVariantRequirement]:
    with _VARIANT_HASH_LOCK:
        return _VARIANT_REQUIREMENT_LAST_KNOWN.get(key[:2])


def _variant_requirement_may_be_forgotten() -> bool:
    with _VARIANT_HASH_LOCK:
        return _VARIANT_REQUIREMENT_FORGOTTEN


def _build_gguf_variant_requirements(
    siblings: list, repo_id: Optional[str] = None
) -> dict[str, _GgufVariantRequirement]:
    return build_gguf_variant_plans(siblings, repo_id) or precision_folder_plans(siblings)


def gguf_variant_requirements(
    repo_id: str,
    variant: str,
    hf_token: Optional[str] = None,
) -> Optional[_GgufVariantRequirement]:
    # Scopes are never in the quant listing, so they would refetch model_info every call.
    if _is_scope_key(variant):
        return None
    key = _variant_hash_cache_key(repo_id, variant, hf_token)
    cached = _variant_requirement_cache_get(key)
    if cached is not None:
        return cached
    requirements = _fetch_gguf_variant_requirements(repo_id, hf_token, variant = variant.lower())
    return requirements.get(variant.lower())


def _fetch_gguf_variant_requirements(
    repo_id: str,
    hf_token: Optional[str] = None,
    *,
    siblings: Optional[list] = None,
    variant: str = "",
) -> dict[str, _GgufVariantRequirement]:
    repo_key = _variant_repo_cache_key(repo_id, hf_token)
    if siblings is None:
        if _variant_requirement_neg_cache_active(repo_key):
            return {}
        try:
            from huggingface_hub import HfApi
            info = call_with_anonymous_retry(
                lambda token: HfApi(token = token).model_info(
                    repo_id,
                    files_metadata = True,
                    timeout = _GGUF_METADATA_TIMEOUT_SECONDS,
                ),
                hf_token,
            )
        except Exception as e:
            logger.warning(
                "model_info failed resolving GGUF files for %s: %s",
                repo_id,
                download_registry.scrub_secrets(str(e), hf_token = hf_token),
            )
            _variant_requirement_neg_cache_set(repo_key)
            return {}
        siblings = list(info.siblings)
    requirements = _build_gguf_variant_requirements(siblings, repo_id)
    if variant and variant not in requirements:
        requirements |= build_gguf_variant_plans(siblings, repo_id, only = variant)
    if requirements:
        _variant_requirement_cache_set_many(repo_id, hf_token, requirements)
    _variant_requirement_neg_cache_clear(repo_key)
    return requirements


def _gguf_all_variant_requirements(
    repo_id: str,
    hf_token: Optional[str] = None,
    *,
    siblings: Optional[list] = None,
) -> dict[str, _GgufVariantRequirement]:
    return _fetch_gguf_variant_requirements(repo_id, hf_token, siblings = siblings)


def _hf_update_requirements(repo_id: str) -> Optional[dict[str, _GgufVariantRequirement]]:
    """Return upstream plans for an additive verdict, {} for no verdict, or None outside ModelScope."""
    siblings = hf_upstream_siblings(repo_id)
    if siblings is None:
        return None
    return _build_gguf_variant_requirements(siblings, repo_id) if siblings else {}


def hf_upstream_siblings(repo_id: str) -> Optional[list]:
    """ModelScope can lag upstream: returns HF's files, [] for no verdict, None outside ModelScope."""
    try:
        from utils.hub_settings import active_source, hugging_face_endpoint, MODELSCOPE

        if active_source() != MODELSCOPE:
            return None
        if hf_env_offline():
            return []
        from hub.modelscope.upstream import has_explicit_repo_alias

        if has_explicit_repo_alias("model", repo_id):
            return []
        endpoint = hugging_face_endpoint()
    except Exception:
        return []
    key = (endpoint, repo_id.lower())
    now = time.monotonic()
    with _VARIANT_HASH_LOCK:
        cached = _HF_UPSTREAM_SIBLINGS.get(key)
        if cached is not None:
            known, stamp = cached
            if now - stamp < (_HF_UPDATE_POS_TTL if known is not None else _HF_UPDATE_NEG_TTL):
                return known or []
        if now < _HF_UPDATE_COOLDOWNS.get(endpoint, 0.0):
            return []
    from huggingface_hub.errors import OfflineModeIsEnabled

    unreachable = False
    try:
        from huggingface_hub import HfApi
        info = HfApi(endpoint = endpoint, token = False).model_info(
            repo_id,
            files_metadata = True,
            timeout = _HF_UPDATE_TIMEOUT_SECONDS,
        )
        found: Optional[list] = list(info.siblings or ())
    except OfflineModeIsEnabled:
        return []
    except Exception as e:
        from core.inference.hub_reachability import connection_failed, httpx_modules

        logger.debug("Hugging Face hashes for the update check of %s unavailable: %s", repo_id, e)
        found = None
        unreachable = connection_failed(e) or any(
            isinstance(e, httpx.TransportError) for httpx in httpx_modules()
        )
    now = time.monotonic()
    with _VARIANT_HASH_LOCK:
        if unreachable:
            for host, retry_at in tuple(_HF_UPDATE_COOLDOWNS.items()):
                if now >= retry_at:
                    _HF_UPDATE_COOLDOWNS.pop(host)
            _HF_UPDATE_COOLDOWNS[endpoint] = now + _HF_UPDATE_NEG_TTL
        _HF_UPSTREAM_SIBLINGS[key] = (found, now)
        _HF_UPSTREAM_SIBLINGS.move_to_end(key)
        while len(_HF_UPSTREAM_SIBLINGS) > _VARIANT_HASH_MAX:
            _HF_UPSTREAM_SIBLINGS.popitem(last = False)
    return found or []


def _manifest_variant_blob_hashes(
    repo_id: str,
    variant: str,
    *,
    include_companions: bool = True,
    repo_cache_dir: Optional[Path] = None,
) -> frozenset[str]:
    manifest = download_manifest.read_manifest(
        "model",
        repo_id,
        variant,
        hub_cache = repo_cache_dir.parent if repo_cache_dir is not None else None,
    )
    if manifest is None:
        return frozenset()
    variant_key = variant.lower()
    hashes: set[str] = set()
    for expected in manifest.expected_files:
        if not expected.sha256:
            continue
        if include_companions:
            hashes.add(expected.sha256)
            continue
        if is_main_gguf_variant_path(expected.path, variant_key):
            hashes.add(expected.sha256)
    return frozenset(hashes)


def gguf_variant_blob_hashes(
    repo_id: str,
    variant: str,
    hf_token: Optional[str] = None,
    *,
    include_companions: bool = True,
    allow_remote: bool = True,
    repo_cache_dir: Optional[Path] = None,
) -> frozenset[str]:
    key = _variant_blob_hash_cache_key(
        repo_id,
        variant,
        hf_token,
        include_companions,
    )
    cached = _variant_hash_cache_get(key)
    if cached is not None:
        return cached
    hashes = _manifest_variant_blob_hashes(
        repo_id,
        variant,
        include_companions = include_companions,
        repo_cache_dir = repo_cache_dir,
    )
    if hashes:
        return hashes
    requirement_key = _variant_hash_cache_key(repo_id, variant, hf_token)
    requirement = _variant_requirement_cache_get(requirement_key)
    if requirement is None and allow_remote:
        requirement = gguf_variant_requirements(repo_id, variant, hf_token)
    if requirement is not None:
        hashes = requirement.required_hashes if include_companions else requirement.main_hashes
        if hashes:
            _variant_hash_cache_set(key, hashes)
        return hashes
    return frozenset()


def _is_scope_key(variant: str) -> bool:
    """An @-prefixed key is a download scope, not a quant; listing it would duplicate its file."""
    return variant.startswith("@")


def _quants_from_state(
    repo_id: str, hub_cache: Optional[Path]
) -> Optional[tuple[list[GgufVariantInfo], bool]]:
    """Scope-only state returns None so the caller never serves a phantom .gguf."""
    partial = list_partial_gguf_variants_from_state(repo_id, hub_cache = hub_cache)
    if partial is None:
        return None
    variants, has_vision = partial
    variants = [v for v in variants if not (v.quant and _is_scope_key(v.quant))]
    if not variants:
        return None
    return variants, has_vision


def _variant_dependency_key(repo_id: str, filename: str) -> Optional[str]:
    try:
        from core.inference.video_gguf_default import _h3_task_of

        if _h3_task_of(filename):
            from core.inference.video_minimax_h3 import h3_text_encoder_filename
            return f"minimax-h3:{h3_text_encoder_filename(filename)}"
        from core.inference.diffusion_families import (
            detect_family_for_pick,
            sd_cpp_text_encoders_for,
        )

        fam = detect_family_for_pick(repo_id, filename)
        if fam is None:
            return None
        if fam.name == "ideogram-4":
            pick = hashlib.sha256(filename.lower().encode("utf-8")).hexdigest()[:16]
            return f"{fam.name}:{pick}"
        inner_dim = None
        if fam.name == "flux.2-klein":
            from core.inference.diffusion_compat import flux2_inner_dim_for_pick
            from core.inference.family_name_match import model_identity

            inner_dim = flux2_inner_dim_for_pick(repo_id, filename, allow_network = False)
            identity = f"{model_identity(repo_id)}/{filename}".lower()
            sized = re.search(r"(?<![a-z0-9])(?:4b|9b)(?![a-z0-9])", identity)
            if (
                inner_dim is None
                and sized is None
                and "klein4b" not in identity
                and "klein9b" not in identity
            ):
                unknown = hashlib.sha256(filename.lower().encode("utf-8")).hexdigest()[:16]
                return f"{fam.name}:unknown:{unknown}"
        encoders = sd_cpp_text_encoders_for(fam, repo_id, filename, inner_dim = inner_dim)
        digest = hashlib.sha256(
            "\n".join("/".join(str(part) for part in entry) for entry in encoders).encode("utf-8")
        ).hexdigest()[:16]
        return f"{fam.name}:{digest}"
    except Exception as e:
        logger.debug("Dependency key unavailable for %s/%s: %s", repo_id, filename, e)
        return None


def variant_remaining_bytes(
    repo_id: str,
    requirement,
    repo_cache_dir: Optional[Path] = None,
) -> Optional[int]:
    """Priced in the row's root, not the active one; shards elsewhere earn no resume credit."""
    if requirement is None or not requirement.required_hashes:
        return None
    try:
        have = download_registry.existing_blob_bytes(
            "model",
            repo_id,
            requirement.required_hashes,
            root = repo_cache_dir.parent if repo_cache_dir is not None else None,
        )
    except Exception as e:
        logger.warning(f"Remaining-bytes lookup failed for {repo_id}: {e}")
        return None
    return max(0, requirement.download_size_bytes - have)


def variant_remaining_bytes_from_state(
    repo_id: str, variant: str, repo_cache_dir: Optional[Path]
) -> Optional[int]:
    """Not capped by row size: an early interruption leaves fewer shards than the transfer."""
    if not variant:
        return None
    try:
        manifest = download_manifest.read_manifest(
            "model",
            repo_id,
            variant,
            hub_cache = repo_cache_dir.parent if repo_cache_dir is not None else None,
        )
    except Exception as e:
        logger.warning(f"Manifest read failed while pricing {repo_id} [{variant}]: {e}")
        return None
    if manifest is None or not manifest.expected_files:
        return None
    return variant_remaining_bytes(
        repo_id,
        plan_from_expected_files(variant, manifest.expected_files),
        repo_cache_dir,
    )


def _audio_cpp_remaining_bytes(
    repo_id: str, key: str, missing_files: list, missing_companion_bytes: Optional[int]
) -> Optional[int]:
    """Resume bytes: whole manifest, else missing files; the generic plan's one GGUF per quant drops components."""
    try:
        manifest = download_manifest.read_manifest("model", repo_id, key)
        files = manifest.expected_files if manifest is not None else ()
        if files:
            have = download_registry.existing_blob_bytes(
                "model", repo_id, frozenset(f.sha256 for f in files if f.sha256)
            )
            return max(0, sum(max(0, int(f.size or 0)) for f in files) - have)
    except Exception as e:
        logger.warning(f"Manifest pricing failed for {repo_id} [{key}]: {e}")
    if missing_companion_bytes is None:
        return None
    return sum(size for _path, size in missing_files) + missing_companion_bytes


def _partial_transport_for_variant(
    repo_id: str,
    variant: str,
    repo_cache_dir: Optional[Path] = None,
) -> Optional[str]:
    return hf_cache_scan.partial_transport_for(
        "model",
        repo_id,
        variant,
        repo_cache_dir,
    )


def _partial_resumable_for_variant(
    repo_id: str,
    variant: str,
    repo_cache_dir: Optional[Path] = None,
) -> bool:
    return hf_cache_scan.partial_resume_available(
        "model",
        repo_id,
        variant,
        repo_cache_dir,
    )


def _snapshot_file_hashes(repo_id: str, commit: str, hf_token: Optional[str]) -> dict[str, str]:
    key = (repo_id.lower(), commit, hf_cache_scan.token_fingerprint(hf_token))
    with _VARIANT_HASH_LOCK:
        cached = _SNAPSHOT_FILE_HASHES.get(key)
    if cached is not None and (
        cached[1] is None or (time.monotonic() - cached[1]) < _VARIANT_REQUIREMENT_NEG_TTL
    ):
        return cached[0]
    try:
        from huggingface_hub import HfApi

        info = call_with_anonymous_retry(
            lambda token: HfApi(token = token).model_info(
                repo_id,
                revision = commit,
                files_metadata = True,
                timeout = _GGUF_METADATA_TIMEOUT_SECONDS,
            ),
            hf_token,
        )
        hashes = {
            s.rfilename: sha
            for s in info.siblings
            if isinstance(s.rfilename, str) and (sha := sibling_sha256(s))
        }
        failed_at = None
    except Exception as e:
        logger.warning(
            "model_info failed resolving %s at %s: %s",
            repo_id,
            commit,
            download_registry.scrub_secrets(str(e), hf_token = hf_token),
        )
        hashes, failed_at = {}, time.monotonic()
    with _VARIANT_HASH_LOCK:
        _SNAPSHOT_FILE_HASHES[key] = (hashes, failed_at)
        _SNAPSHOT_FILE_HASHES.move_to_end(key)
        while len(_SNAPSHOT_FILE_HASHES) > _VARIANT_HASH_MAX:
            _SNAPSHOT_FILE_HASHES.popitem(last = False)
    return hashes


def _local_main_gguf_blobs_by_quant(
    repo_id: str,
    repo_cache_dir: Optional[Path] = None,
    hf_token: Optional[str] = None,
    *,
    commit: Optional[str] = None,
) -> dict[str, dict[str, set[str]]]:
    """Shared companions are copied into every quant bucket, so update checks need no remote call."""
    result: dict[str, dict[str, set[str]]] = {}
    companion_blobs: dict[str, set[str]] = {}
    try:
        from hub.services.models import cache_inventory

        # This repo's folders only: a scan of every cached repo held the list back (#26697).
        repos = cache_inventory.cached_model_repo_infos(repo_id, repo_cache_dir)
    except Exception as e:
        logger.warning("Failed to scan local GGUF blobs for %s: %s", repo_id, e)
        return result

    for repo_info in repos:
        for path, hashes in cache_inventory._repo_gguf_blob_map(
            repo_info,
            include_companions = True,
            snapshot_hashes = lambda revision: _snapshot_file_hashes(repo_id, revision, hf_token),
            commit = commit,
        ).items():
            normalized = str(path).replace("\\", "/")
            if not hashes:
                continue
            if _is_imatrix_filename(normalized):
                continue
            if _is_mmproj_filename(normalized) or _is_mtp_drafter_path(normalized):
                companion_blobs.setdefault(normalized, set()).update(
                    str(blob) for blob in hashes if blob
                )
                continue
            quant = gguf_variant_key(normalized).lower()
            # Needs the bare quant token: a qualified key misreads the endian check.
            if is_big_endian_gguf_path(normalized, extract_quant_label(normalized)):
                continue
            bucket = result.setdefault(quant, {}).setdefault(normalized, set())
            bucket.update(str(blob) for blob in hashes if blob)
    if companion_blobs:
        for local_blobs in result.values():
            for path, hashes in companion_blobs.items():
                local_blobs.setdefault(path, set()).update(hashes)
    return result


def _size_identity_matches(local_set: set[str], remote_size: int) -> bool:
    """Size alone judges no-blob files: missing an equal-size requant beats a phantom update."""
    size = int(remote_size or 0)
    if size <= 0:
        return False
    from hub.services.models import cache_inventory

    return cache_inventory.local_size_identity(size) in local_set


def _variant_update_available_from_requirement(
    local_blobs: dict[str, set[str]],
    requirement: Optional[_GgufVariantRequirement],
    variant: str,
    alternates: Optional[dict[str, frozenset[str]]] = None,
    *,
    missing_is_update: bool = True,
) -> bool:
    if requirement is None or not local_blobs:
        return False
    local_by_posix = {path.replace("\\", "/"): blobs for path, blobs in local_blobs.items()}
    for expected in requirement.expected_files:
        path = str(expected.path).replace("\\", "/")
        if not (
            is_main_gguf_variant_path(path, variant)
            or _is_mmproj_filename(path)
            or _is_mtp_drafter_path(path)
        ):
            continue
        remote_blob = expected.sha256
        if not remote_blob:
            continue
        local_set = local_by_posix.get(path)
        if not local_set:
            if missing_is_update:
                return True
            continue
        if remote_blob in local_set:
            continue
        # An earlier blob declared equivalent in unsloth_alternates.json is current too.
        if alternates and local_set & alternates.get(path, frozenset()):
            continue
        if _size_identity_matches(local_set, expected.size):
            continue
        return True
    return False


def delete_variant_incomplete_blobs_result(
    repo_id: str,
    variant: str,
    hf_token: Optional[str],
    *,
    extra_hashes: frozenset[str] = frozenset(),
    companions: bool = True,
    root: Optional[Path] = None,
) -> VariantIncompleteDeleteResult:
    # With a sibling downloading, companions=False keeps a shared mmproj.
    target_hashes = (
        gguf_variant_blob_hashes(repo_id, variant, hf_token, include_companions = companions)
        | extra_hashes
    )
    if not target_hashes:
        has_variant_partial_state = hf_cache_scan.is_variant_partial(
            repo_id,
            variant,
            incomplete_blob_hashes = set(),
            variant_blob_hashes = frozenset(),
        )
        has_repo_partials = bool(download_registry.incomplete_blob_hashes("model", repo_id))
        return VariantIncompleteDeleteResult(
            deleted = 0,
            unresolved = has_variant_partial_state and has_repo_partials,
        )
    deleted = 0
    # Exact-case match only, so a case-variant sibling repo's partials are never unlinked.
    for entry in iter_destructive_repo_cache_dirs("model", repo_id, root = root):
        blobs_dir = entry / "blobs"
        if not blobs_dir.is_dir():
            continue
        try:
            candidates = list(blobs_dir.iterdir())
        except OSError as e:
            logger.warning(f"Failed to list partial blobs in {blobs_dir}: {e}")
            continue
        for incomplete in candidates:
            try:
                if not incomplete.is_file():
                    continue
                if incomplete_blob_hash(incomplete.name) not in target_hashes:
                    continue
                incomplete.unlink()
                deleted += 1
            except OSError as e:
                logger.warning(f"Failed to unlink {incomplete}: {e}")
    return VariantIncompleteDeleteResult(deleted = deleted, unresolved = False)


def _snapshot_scope_for_request(repo_id: str, local_path: Optional[str]) -> Optional[Path]:
    """A row pinned to a snapshot loads only from it, so readiness is counted there."""
    if not local_path:
        return None
    try:
        local = Path(local_path).expanduser().resolve(strict = False)
    except (OSError, RuntimeError, ValueError):
        return None
    if local.parent.name != "snapshots" or not local.is_dir():
        return None
    expected = repo_cache_dir_name("model", repo_id).lower()
    return local if local.parent.parent.name.lower() == expected else None


def pinned_snapshot_for_request(repo_id: str, local_path: Optional[str]) -> Optional[str]:
    scope = _snapshot_scope_for_request(repo_id, local_path)
    return str(scope) if scope is not None else None


def _repo_cache_dir_for_request(repo_id: str, local_path: Optional[str]) -> Path:
    expected_name = repo_cache_dir_name("model", repo_id).lower()
    if local_path:
        try:
            local = Path(local_path).expanduser().resolve(strict = False)
            for candidate in (local, *local.parents):
                if candidate.name.lower() == expected_name:
                    return candidate
        except (OSError, RuntimeError, ValueError):
            pass
    from utils.hf_cache_settings import get_hf_cache_paths

    return get_hf_cache_paths().hub_cache / repo_cache_dir_name("model", repo_id)


def _mark_empty_dir_cleanables(
    repo_id: str,
    response: GgufVariantsResponse,
    repo_cache_dir: Optional[Path] = None,
) -> GgufVariantsResponse:
    try:
        empty_labels = (
            list_empty_gguf_variant_dirs(repo_id, root = repo_cache_dir.parent)
            if repo_cache_dir is not None
            else list_empty_gguf_variant_dirs(repo_id)
        )
    except Exception as e:
        logger.warning(f"Failed to scan empty GGUF variant folders for {repo_id}: {e}")
        return response
    if not empty_labels:
        return response
    empty_by_key = {label.lower(): label for label in empty_labels}
    variants = list(response.variants)
    listed = {v.quant.lower() for v in variants}
    for i, v in enumerate(variants):
        if v.quant.lower() in empty_by_key and not v.downloaded and not v.partial:
            variants[i] = v.model_copy(update = {"partial": True})
    for key, label in sorted(empty_by_key.items()):
        if key not in listed:
            variants.append(
                GgufVariantDetail(
                    filename = f"{label}.gguf", quant = label, partial = True, cleanable = True
                )
            )
    return response.model_copy(update = {"variants": variants})


def _direct_gguf_loads(path: Path) -> bool:
    """Mirrors detect_gguf_model: refuses companion files and big-endian builds."""
    # Use the load extractor: the hub one disagrees on F16-be-checkpoint-Q4_K_M.
    from utils.models.model_config import _extract_quant_label

    context = f"{path.parent.name}/{path.name}"
    return not (
        _is_mmproj_filename(path.name)
        or _is_mtp_drafter_path(context)
        or _is_imatrix_filename(path.name)
        or is_big_endian_gguf_path(context, _extract_quant_label(context))
        or is_appledouble_metadata(path)
    )


# llama.cpp split grammar wants exactly five digits, unlike the cache scan's form.
_DIRECT_SPLIT_RE = re.compile(r"^(?P<stem>.+)-(?P<index>\d{5})-of-(?P<total>\d{5})$", re.IGNORECASE)


def _direct_gguf_split_is_whole(path: Path) -> bool:
    """Split siblings must sit beside the main shard for llama.cpp; unknown reports whole."""
    match = _DIRECT_SPLIT_RE.match(path.name.rsplit(".", 1)[0])
    if match is None:
        return True
    total = int(match.group("total"))
    if total < 2:
        return True
    sibling = re.compile(
        re.escape(match.group("stem"))
        + r"-(\d{"
        + str(len(match.group("index")))
        + r"})-of-"
        + re.escape(match.group("total"))
        + r"\.gguf$",
        re.IGNORECASE,
    )

    def _indexes_beside(target: Path, pattern) -> set:
        return {
            int(m.group(1))
            for p in target.parent.iterdir()
            if (m := pattern.match(p.name)) and p.is_file() and p.stat().st_size > 0
        }

    def _target_set_is_whole(target: Path) -> bool:
        """Checks the symlink target's own split total, since the load launches what it declares."""
        m = _DIRECT_SPLIT_RE.match(target.name.rsplit(".", 1)[0])
        if m is None:
            return True
        target_total = int(m.group("total"))
        pattern = re.compile(
            re.escape(m.group("stem"))
            + r"-(\d{"
            + str(len(m.group("index")))
            + r"})-of-"
            + re.escape(m.group("total"))
            + r"\.gguf$",
            re.IGNORECASE,
        )
        return _indexes_beside(target, pattern) >= set(range(1, target_total + 1))

    try:
        found = _indexes_beside(path, sibling)
        if not found >= set(range(1, total + 1)) and path.is_symlink():
            # Siblings resolve from the TARGET, so a renamed alias loads the target's set.
            return _target_set_is_whole(path.resolve())
    except OSError:
        return True
    # Match indexes, not counts: a stray must not cover a missing shard; zero-byte ones are torn.
    return found >= set(range(1, total + 1))


# Only enumerates candidates for the resolver; drift costs a candidate, not a verdict.
_KNOWN_QUANT_RE = re.compile(
    r"(UD-)?"
    r"(MXFP[0-9]+(?:_[A-Z0-9]+)*"
    r"|NVFP[0-9]+(?:_[A-Z0-9]+)*"
    r"(?=(?:-[0-9]+(?:[.][0-9]+)?bpw)?(?:-[0-9]{3,}-of-[0-9]{3,})?(?:[.]gguf)?$)"
    r"|IQ[0-9]+_[A-Z]+(?:_[A-Z0-9]+)?"
    r"|P?TQ[0-9]+_[0-9]+"
    r"|Q[0-9]+_K_[A-Z]+"
    r"|P?Q[0-9]+_(?:[0-9]+(?:_G[0-9]+)?|G[0-9]+)"
    r"|Q[0-9]+_K"
    r"|BF16|F16|F32)"
    r"(-[0-9]+(?:\.[0-9]+)?bpw)?",
    re.IGNORECASE,
)


def _will_serve(resolved: Optional[str]) -> bool:
    """The resolver accepts empty or torn files; this checks what llama-server would open."""
    if not resolved:
        return False
    try:
        path = Path(resolved)
        # Use stat(): exists() swallows OSError on 3.14, such as a sharing violation.
        try:
            size = path.stat().st_size
        except (FileNotFoundError, NotADirectoryError):
            return False
        return size > 0 and _direct_gguf_split_is_whole(path)
    except OSError:
        return True


def _loadable_variants(identifier: str, variants):
    from utils.models.model_config import _find_local_gguf_by_variant

    # Only directories consult the variant. stat(), not is_file(): a locked file stays unanswered.
    import stat as _stat

    try:
        if _stat.S_ISREG(Path(identifier).expanduser().stat().st_mode):
            return None
    except (FileNotFoundError, NotADirectoryError):
        pass
    except OSError:
        return None

    # Confirm each alias so a wrong file is never advertised.
    accepted: list = []
    seen = set()
    for variant in variants:
        quant = getattr(variant, "quant", None)
        if not isinstance(quant, str) or not quant:
            continue
        try:
            bound = _find_local_gguf_by_variant(identifier, quant)
            if not _will_serve(bound):
                continue
        except Exception:
            continue
        key = quant.strip().lower()
        if key not in seen:
            seen.add(key)
            accepted.append(quant)
        # Try the unresolved path first, as the resolver does, for symlinks out of tree.
        relative = Path(bound).name
        for base_raw, bound_path in (
            (Path(identifier).expanduser(), Path(bound)),
            (Path(identifier).expanduser().resolve(), Path(bound).resolve()),
        ):
            try:
                base = base_raw.parent if base_raw.is_file() else base_raw
                relative = bound_path.relative_to(base).as_posix()
                break
            except (OSError, ValueError):
                continue
        basename = Path(bound).name
        derived = {
            re.sub(r"-\d{3,}-of-\d{3,}$", "", relative.rsplit(".", 1)[0]),
            re.sub(r"-\d{3,}-of-\d{3,}$", "", basename.rsplit(".", 1)[0]),
        }
        for match in _KNOWN_QUANT_RE.finditer(basename.rsplit(".", 1)[0]):
            prefix, core, bpw = match.group(1) or "", match.group(2), match.group(3) or ""
            derived.add(f"{prefix}{core}")
            if bpw:
                derived.add(f"{prefix}{core}{bpw}")
        for spelling in sorted(derived):
            key = spelling.strip().lower()
            if not key or key in seen:
                continue
            seen.add(key)
            try:
                if _will_serve(_find_local_gguf_by_variant(identifier, spelling)):
                    accepted.append(spelling)
            except Exception:
                continue
    return accepted


def _loads_without_variant(identifier: str) -> bool:
    from utils.models.model_config import detect_gguf_model
    try:
        return _will_serve(detect_gguf_model(identifier))
    except Exception:
        return False


def _complete_quants_under(snapshot: str):
    """None on scan error, so rows keep reporting downloaded rather than unusable."""
    try:
        complete = hf_cache_scan.complete_snapshot_variants(snapshot)
    except Exception:
        return None
    if complete is None:
        return None
    return complete


def _complete_with_servable(snapshot: str, complete, variants):
    """Ask the resolver too: the scan's looser split grammar can misread a file."""
    if complete is None:
        return None
    from utils.models.model_config import _find_local_gguf_by_variant

    repaired = set(complete)
    for variant in variants:
        quant = getattr(variant, "quant", None)
        if not isinstance(quant, str) or not quant or quant in repaired:
            continue
        try:
            if _will_serve(_find_local_gguf_by_variant(snapshot, quant)):
                repaired.add(quant)
        except Exception:
            continue
    return repaired


# Coalesce identical scans: aborted requests can't stop them and they exhausted the executor.
_VARIANTS_INFLIGHT: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()

# Not the default executor: stalled Hub listings blocked every asyncio.to_thread caller (#14038).
_HUB_LISTING_POOL = ThreadPoolExecutor(thread_name_prefix = "gguf-hub-listing")
_DISK_LISTING_POOL = ThreadPoolExecutor(thread_name_prefix = "gguf-disk-listing")


async def listing_thread(offline: bool, fn, /, *args, **kwargs):
    loop = asyncio.get_running_loop()
    call = functools.partial(contextvars.copy_context().run, fn, *args, **kwargs)
    return await loop.run_in_executor(_DISK_LISTING_POOL if offline else _HUB_LISTING_POOL, call)


async def _shared_variants_scan(
    key: tuple,
    compute,
    offline: bool = False,
):
    loop = asyncio.get_running_loop()
    inflight = _VARIANTS_INFLIGHT.get(loop)
    if inflight is None:
        inflight = {}
        _VARIANTS_INFLIGHT[loop] = inflight

    task = inflight.get(key)
    if task is None:
        task = asyncio.ensure_future(listing_thread(offline, compute))

        def _release(finished: asyncio.Future) -> None:
            inflight.pop(key, None)
            if not finished.cancelled():
                finished.exception()

        inflight[key] = task
        task.add_done_callback(_release)
    # Shielded: one caller giving up must not cancel the scan others await.
    return await asyncio.shield(task)


class VariantsAnswer(NamedTuple):
    """context_source is the listing's directory; None means the repo's caches answered."""

    response: GgufVariantsResponse
    context_source: Optional[str]
    # If False the caller may not read the repo's caches; use repo id, not context_source.
    cache_authorized: bool = True
    # Per-quant source for row metadata when one shared directory cannot answer.
    variant_context_sources: Optional[dict[str, str]] = None
    says_audio_cpp: bool = False
    mixed_model: Optional[AudioCppModel] = None


def _default_variant_candidates(variants, repo_id: Optional[str] = None) -> list[str]:
    return [v.filename for v in default_gguf_scope(variants, repo_id, key = lambda v: v.quant)]


def _default_variant_key(variants, repo_id: Optional[str] = None) -> Optional[str]:
    """Returns the listed key because custom-folder builds can share a derived quant key."""
    from core.inference.video_gguf_default import default_for_this_pc

    best = pick_best_gguf(_default_variant_candidates(variants, repo_id))
    best = default_for_this_pc(best, [v.filename for v in variants], repo_id)
    if not best:
        return None
    listed = next((v.quant for v in variants if v.filename == best and v.quant), None)
    return listed or gguf_variant_key(best)


def _says_audio_cpp(info) -> bool:
    from core.inference.audio_cpp_models import (
        AUDIO_CPP_ARCHITECTURE,
        REPO_TAGS,
        copied_package_files,
    )

    gguf = getattr(info, "gguf", None)
    architecture = gguf.get("architecture") if isinstance(gguf, dict) else None
    tags = {str(tag).lower() for tag in getattr(info, "tags", None) or ()}
    files = [s.rfilename for s in getattr(info, "siblings", None) or ()]
    return (
        architecture == AUDIO_CPP_ARCHITECTURE
        or bool(REPO_TAGS & tags)
        or bool(copied_package_files(files))
    )


async def _audio_cpp_variants_answer(
    repo_id: str, hf_token: Optional[str], offline: bool
) -> Optional[VariantsAnswer]:
    from core.inference import audio_cpp_models
    from core.inference.audio_cpp_failures import estimate_resident_gb, gpu_estimate_applies
    from core.inference.audio_cpp_server import runs_off_torch_gpu

    text = (repo_id or "").strip()
    umbrella = audio_cpp_models.is_umbrella_id(text)
    real_repo = audio_cpp_models.repo_of(text) or text
    network = not (offline or hf_env_offline())
    if account_access.managed_account():
        # Offline: disk pool and disk-only grant check, never queued behind Hub listings.
        await listing_thread(
            not network,
            account_access.require_model_access,
            real_repo,
            **({"hf_token": hf_token} if network else {"offline": True}),
        )
    try:
        model = await listing_thread(
            not network, audio_cpp_models.resolve, text, None, hf_token, network = network
        )
    except Exception as exc:  # noqa: BLE001 - the generic lister reports an unreadable repo
        logger.debug("audio.cpp variants for %s unavailable: %s", text, exc)
        model = None
    if model is None:
        if umbrella:
            raise HTTPException(status_code = 404, detail = f"No GGUF variants found in {text}.")
        return None
    from core.inference import audio_cpp_files

    @functools.cache
    def _companion_sizes(required):
        companions = [
            audio_cpp_models.resolve(c.id, c.variant, hf_token, network = network) for c in required
        ]
        companion_bytes = sum(c.variant.size_bytes for c in companions if c is not None)
        if None in companions:
            return False, companion_bytes, None
        missing = [c for c in companions if audio_cpp_files.cached_files(c) is None]
        return not missing, companion_bytes, sum(c.variant.size_bytes for c in missing)

    def _details():
        try:
            incomplete = download_registry.incomplete_blob_hashes(
                "model", model.repo_id, active_only = True
            )
        except Exception as e:
            logger.warning(f"Partial check failed for {model.id}: {e}")
            incomplete = set()
        # A file every row lists says nothing about one row.
        counts: dict[str, int] = {}
        for variant in model.variants:
            for path in {f.path for f in variant.files}:
                counts[path] = counts.get(path, 0) + 1
        gpu_placed = functools.cache(gpu_estimate_applies)
        other_card = functools.cache(runs_off_torch_gpu)
        rows = []
        for variant in model.variants:
            row_model = model.with_variant(variant)
            companions_cached, companion_bytes, missing_companion_bytes = _companion_sizes(
                row_model.companions
            )
            downloaded = companions_cached and audio_cpp_files.is_downloaded(row_model)
            partial = False
            remaining = None
            packaged = row_model.is_package or row_model.spec_packaged
            key = gguf_variant_key(variant.primary) if umbrella and not packaged else variant.key
            if not downloaded:
                missing_files = audio_cpp_files.missing_files(row_model)
                missing = {path for path, _size in missing_files}
                own_cached = any(
                    f.path not in missing and counts.get(f.path, 0) == 1 for f in variant.files
                )
                try:
                    partial = own_cached or hf_cache_scan.is_variant_partial(
                        model.repo_id,
                        key,
                        incomplete_blob_hashes = incomplete,
                        variant_blob_hashes = gguf_variant_blob_hashes(
                            model.repo_id,
                            key,
                            hf_token,
                            include_companions = False,
                            allow_remote = False,
                        ),
                    )
                except Exception as e:
                    logger.warning(f"Partial check failed for {model.id} [{variant.key}]: {e}")
                    partial = own_cached
                if partial:
                    remaining = (
                        None
                        if packaged
                        else variant_remaining_bytes_from_state(model.repo_id, key, None)
                    )
                    if remaining is None:
                        remaining = _audio_cpp_remaining_bytes(
                            model.repo_id, key, missing_files, missing_companion_bytes
                        )
            rows.append(
                GgufVariantDetail(
                    filename = variant.main_file,
                    quant = variant.key,
                    display_label = variant.label,
                    size_bytes = variant.size_bytes,
                    download_size_bytes = variant.size_bytes + companion_bytes,
                    estimated_resident_gb = (
                        None
                        if row_model.cpu_only or not gpu_placed(row_model.audio_type)
                        else 0.0
                        if other_card()
                        else estimate_resident_gb(variant.size_bytes, row_model.family)
                    ),
                    audio_tools = list(row_model.tools),
                    download_remaining_bytes = remaining,
                    downloaded = downloaded,
                    partial = partial,
                    partial_transport = (
                        _partial_transport_for_variant(model.repo_id, key) if partial else None
                    ),
                    partial_resumable = partial
                    and _partial_resumable_for_variant(model.repo_id, key),
                )
            )
        return rows

    details = await listing_thread(not network, _details)
    loadable = [row.quant for row in details if row.downloaded]
    return VariantsAnswer(
        GgufVariantsResponse(
            repo_id = model.id,
            variants = details,
            has_vision = False,
            default_variant = model.default_variant,
            audio_tool_variants = model.tool_variants,
            dependencies_resolved = True,
            loadable_variants = loadable,
            loadable = bool(loadable),
        ),
        None,
        cache_authorized = False,
        mixed_model = model if model.others else None,
    )


def _beside_audio_rows(listed: VariantsAnswer, audio: VariantsAnswer) -> VariantsAnswer:
    from core.inference import audio_cpp_files

    model = audio.mixed_model
    others = {f.path for f in model.others}
    rest = [row for row in listed.response.variants if row.filename in others]
    hidden_by = {
        row.quant.lower() for row in listed.response.variants if row.filename not in others
    }
    shown = {gguf_variant_family(row.filename) for row in rest}
    hidden = {
        gguf_variant_family(path)
        for path in others
        if gguf_variant_key(path).lower() in hidden_by
        and is_main_gguf_variant_path(path, gguf_variant_family(path))
    } - shown
    kept = {row.quant for row in rest}
    loadable = list(audio.response.loadable_variants or ())
    loadable.extend(key for key in listed.response.loadable_variants or () if key in kept)
    if hidden:
        siblings = [SimpleNamespace(rfilename = f.path, size = f.size) for f in model.others]
        for name in sorted(hidden):
            key = name.lower()
            plan = build_gguf_variant_plans(siblings, model.repo_id, only = key).get(key)
            if not plan or not plan.main_filenames:
                continue
            primary = min(plan.main_filenames)
            variant = replace(model.variant, key = name, primary = primary, files = plan.expected_files)
            ready = audio_cpp_files.is_downloaded(replace(model, variant = variant))
            rest.append(
                GgufVariantDetail(
                    filename = primary,
                    quant = name,
                    size_bytes = plan.main_size_bytes,
                    download_size_bytes = plan.download_size_bytes,
                    downloaded = ready,
                )
            )
            if ready:
                loadable.append(name)
    response = listed.response.model_copy(
        update = {
            "variants": [*audio.response.variants, *rest],
            "default_variant": audio.response.default_variant,
            "audio_tool_variants": audio.response.audio_tool_variants,
            "loadable_variants": loadable,
            "loadable": bool(loadable),
        }
    )
    return listed._replace(response = response)


_VISION_PIPELINE_TAGS = frozenset(
    {"image-text-to-text", "image-to-text", "visual-question-answering"}
)


async def _mlx_precision_variants_answer(
    repo_id: str,
    hf_token: Optional[str],
    offline: bool,
    cache_readable: bool = True,
    info = None,
    check_updates: bool = False,
) -> Optional[VariantsAnswer]:
    if is_local_path(repo_id) or not _is_valid_repo_id(repo_id):
        return None
    from hub.utils.mlx_variants import (
        cached_precision_folders,
        cached_precision_snapshots,
        commit_hashes,
        looks_like_mlx_repo,
        weights_stale,
    )
    from hub.utils.snapshot_filters import (
        precision_variant_subfolders,
        repo_ships_root_safetensors,
    )

    def _listing() -> Optional[GgufVariantsResponse]:
        sizes: dict[str, int] = {}
        hashes: dict[str, Optional[str]] = {}
        cached_folders: dict[str, tuple[Path, dict[str, int], bool]] = {}
        has_vision = False
        if not offline:
            from huggingface_hub import HfApi
            try:
                hub_info = info
                if hub_info is None:
                    hub_info = call_with_anonymous_retry(
                        lambda token: HfApi(token = token).model_info(
                            repo_id, files_metadata = True, timeout = 5.0
                        ),
                        hf_token,
                    )
            except Exception as exc:  # noqa: BLE001 - fall back to the cached copy below
                logger.debug("MLX precision folders for %s unavailable: %s", repo_id, exc)
            else:
                tags = {str(tag).lower() for tag in (hub_info.tags or [])}
                if (
                    "mlx" not in tags
                    and str(hub_info.library_name or "").lower() != "mlx"
                    and not looks_like_mlx_repo(repo_id)
                ):
                    return None
                sizes = {s.rfilename: int(s.size or 0) for s in (hub_info.siblings or [])}
                hashes = {s.rfilename: sibling_sha256(s) for s in (hub_info.siblings or [])}
                has_vision = str(hub_info.pipeline_tag or "").lower() in _VISION_PIPELINE_TAGS
        if not sizes:
            if not cache_readable:
                return None
            for folder, path in cached_precision_folders(repo_id).items():
                try:
                    folder_sizes = {
                        f"{folder}/{child.name}": child.stat().st_size
                        for child in path.iterdir()
                        if child.is_file()
                    }
                except OSError:
                    continue
                cached_folders[folder] = (path, folder_sizes, True)
            # Other refs/main folders (torn, or an unfinished Studio fetch) list as not downloaded.
            for snapshot in cached_precision_snapshots(repo_id):
                try:
                    local_sizes = {
                        path.relative_to(snapshot).as_posix(): path.stat().st_size
                        for path in snapshot.rglob("*")
                        if path.is_file()
                    }
                except OSError:
                    continue
                for folder, names in precision_variant_subfolders(local_sizes).items():
                    if folder not in cached_folders:
                        sizes_of = {name: local_sizes[name] for name in names}
                        cached_folders[folder] = (snapshot / folder, sizes_of, False)
            for path, folder_sizes, _ in cached_folders.values():
                sizes.update(folder_sizes)
                try:
                    config = json.loads((path / "config.json").read_text("utf-8"))
                except (OSError, ValueError):
                    continue
                has_vision = has_vision or (
                    isinstance(config, dict) and isinstance(config.get("vision_config"), dict)
                )
        folders = precision_variant_subfolders(sizes)
        if not folders:
            return None
        online_cache = cache_readable and not cached_folders
        admitted = cached_precision_folders(repo_id) if online_cache else {}
        # A case-insensitive volume still opens a folder the Hub renamed by case.
        folded: dict[str, Path] = {}
        for name, path in admitted.items():
            folded.setdefault(name.lower(), path)
        # A complete cached folder the Hub no longer lists still loads.
        dropped: set[str] = set()
        listed = {folder.lower() for folder in folders}
        for name, path in admitted.items():
            if name.lower() in listed:
                continue
            try:
                local = {
                    f"{name}/{child.name}": child.stat().st_size
                    for child in path.iterdir()
                    if child.is_file()
                }
            except OSError:
                continue
            sizes.update(local)
            folders[name] = list(local)
            listed.add(name.lower())
            dropped.add(name)

        def _weights(names) -> Optional[tuple[str, ...]]:
            # Compare content hashes: two folders can match in size alone.
            found = [hashes.get(name) for name in names if name.lower().endswith(".safetensors")]
            return tuple(sorted(found)) if found and all(found) else None

        root_weights = (
            _weights([name for name in sizes if "/" not in name])
            if repo_ships_root_safetensors(sizes)
            else None
        )

        def _folder_weights(folder: str, files) -> dict[str, tuple[Optional[str], int]]:
            return {
                name[len(folder) + 1 :]: (sha, size)
                for name, sha, size in files
                if name.startswith(f"{folder}/") and name.lower().endswith(".safetensors")
            }

        def _row(folder: str, names) -> GgufVariantDetail:
            if folder in cached_folders:
                complete = cached_folders[folder][0] if cached_folders[folder][2] else None
            else:
                complete = admitted.get(folder) or folded.get(folder.lower())
            checked = (
                check_updates
                and not offline
                and not hf_env_offline()
                and complete is not None
                and bool(hashes)
                and folder not in dropped
            )
            local = (
                commit_hashes(repo_id, complete.parent, hf_token, f"{folder}/") if checked else None
            )
            stale = checked and weights_stale(
                complete,
                _folder_weights(folder, ((n, hashes.get(n), sizes[n]) for n in names)),
                local_hashes = local,
            )
            # Under ModelScope, Hugging Face's hashes catch an update the mirror lags on.
            upstream = (hf_upstream_siblings(repo_id) or []) if checked and not stale else []
            if upstream:
                stale = weights_stale(
                    complete,
                    _folder_weights(
                        folder,
                        ((s.rfilename, sibling_sha256(s), int(s.size or 0)) for s in upstream),
                    ),
                    local_hashes = local,
                    missing_is_update = False,
                )
            return GgufVariantDetail(
                filename = f"{folder}/",
                quant = folder,
                size_bytes = sum(sizes[name] for name in names),
                download_size_bytes = sum(sizes[name] for name in names),
                downloaded = complete is not None,
                update_available = stale,
            )

        rows = sorted(
            (_row(folder, names) for folder, names in folders.items()),
            key = lambda row: row.size_bytes,
        )
        default = next(
            (
                folder
                for folder, names in folders.items()
                if root_weights and _weights(names) == root_weights
            ),
            None,
        )
        loadable = [row.quant for row in rows if row.downloaded]
        return GgufVariantsResponse(
            repo_id = repo_id,
            variants = rows,
            has_vision = has_vision,
            default_variant = default,
            dependencies_resolved = True,
            loadable_variants = loadable,
            variant_format = "mlx",
        )

    response = await listing_thread(offline, _listing)
    if response is None:
        return None
    return VariantsAnswer(response, None, cache_authorized = False)


def _pinned_checkpoint_snapshot(repo_id: str, load_path: Optional[str]) -> Optional[Path]:
    """The row's pinned snapshot, matched against known caches so the caller's path is never opened."""
    if not load_path:
        return None
    from hub.utils.hf_cache_state import iter_repo_cache_dirs
    from hub.utils.host_paths import resolve_host_path_reference

    wanted = os.path.normcase(resolve_host_path_reference(load_path) or load_path)
    for repo_dir in iter_repo_cache_dirs("model", repo_id):
        try:
            snapshots = list((repo_dir / "snapshots").iterdir())
        except OSError:
            continue
        for snapshot in snapshots:
            if wanted in {os.path.normcase(p) for p in (str(snapshot), os.path.realpath(snapshot))}:
                return snapshot
    raise HTTPException(status_code = 400, detail = "The load path is not a cached snapshot.")


async def checkpoint_update_response(
    repo_id: str,
    hf_token: Optional[str],
    load_path: Optional[str] = None,
) -> CheckpointUpdateResponse:
    text = (repo_id or "").strip()
    # Validate before is_local_path, which probes the filesystem (a UNC path reaches the network).
    if not _is_valid_repo_id(text) or is_local_path(text):
        raise HTTPException(status_code = 400, detail = "A Hugging Face repo ID is required.")
    if hf_env_offline():  # before the access check, which can itself ask the Hub
        return CheckpointUpdateResponse(repo_id = text)
    if account_access.managed_account():
        await listing_thread(False, account_access.require_model_access, text, hf_token = hf_token)
    hf_token = account_access.account_hf_token(hf_token)
    from hub.utils.mlx_variants import root_checkpoint_update_available

    # A caller the Hub would refuse learns nothing about the cache.
    if await listing_thread(
        False, hub_cached_read_refused, hf_token, repo_id = text, is_cached = lambda: True
    ):
        return CheckpointUpdateResponse(repo_id = text)
    snapshot = await listing_thread(True, _pinned_checkpoint_snapshot, text, load_path)
    stale = await listing_thread(False, root_checkpoint_update_available, text, hf_token, snapshot)
    if stale is None:
        raise HTTPException(status_code = 503, detail = "Hugging Face did not answer; try again later.")
    return CheckpointUpdateResponse(repo_id = text, update_available = stale)


_LOOKUP_REMOTE_ENV = "UNSLOTH_LOOKUP_TABLE_REMOTE"
_LOOKUP_DEADLINE_S = 2.0
_LOOKUP_CONCURRENCY = 4
_LOOKUP_ARCH_TTL_S = 6 * 3600.0
_LOOKUP_ARCH_FAIL_TTL_S = 600.0
_lookup_arch_cache: dict[tuple[str, str], tuple[Optional[str], float]] = {}
_lookup_arch_lock = threading.Lock()
_lookup_inflight: dict = {}
_LOOKUP_POOL = ThreadPoolExecutor(
    max_workers = _LOOKUP_CONCURRENCY, thread_name_prefix = "gguf-lookup-tables"
)


_DETAILS_POOL = ThreadPoolExecutor(
    max_workers = _LOOKUP_CONCURRENCY, thread_name_prefix = "gguf-details"
)


async def _details_thread(fn, /, *args):
    call = functools.partial(contextvars.copy_context().run, fn, *args)
    return await asyncio.get_running_loop().run_in_executor(_DETAILS_POOL, call)


async def _lookup_thread(fn, /, *args):
    loop = asyncio.get_running_loop()
    call = functools.partial(contextvars.copy_context().run, fn, *args)
    return await loop.run_in_executor(_LOOKUP_POOL, call)


def _claim_lookup(key) -> tuple[Optional[threading.Event], Optional[threading.Event]]:
    with _lookup_arch_lock:
        held = _lookup_inflight.get(key)
        if held is not None:
            return held, None
        own = _lookup_inflight[key] = threading.Event()
        return None, own


def _release_lookup(key, own: threading.Event) -> None:
    """A late worker never drops a newer claim."""
    with _lookup_arch_lock:
        if _lookup_inflight.get(key) is own:
            del _lookup_inflight[key]
    own.set()


async def _wait_for_lookup(done: threading.Event, deadline: float) -> bool:
    loop = asyncio.get_running_loop()
    while not done.is_set():
        if loop.time() >= deadline:
            return False
        await asyncio.sleep(0.02)
    return True


def _release_unrun_lookup(started: list, key, own, task: "asyncio.Future") -> None:
    if not started and (task.cancelled() or task.exception() is not None):
        _release_lookup(key, own)


async def _lookup_await_once(key, deadline: float, fn, /, *args):
    while True:
        held, own = _claim_lookup(key)
        if own is not None:
            break
        if not await _wait_for_lookup(held, deadline):
            return None

    started: list = []
    # Set at the deadline so a worker freeing up mid-cancel skips the call.
    expired = threading.Event()

    def _run():
        started.append(True)
        try:
            return None if expired.is_set() else fn(*args)
        finally:
            _release_lookup(key, own)

    task = asyncio.ensure_future(_lookup_thread(_run))
    task.add_done_callback(functools.partial(_release_unrun_lookup, started, key, own))
    loop = asyncio.get_running_loop()
    done, _pending = await asyncio.wait({task}, timeout = max(0.0, deadline - loop.time()))
    if task not in done:
        expired.set()
        task.cancel()
        return None
    if task.cancelled() or task.exception() is not None:
        return None
    return task.result()


def _cached_hub_repo_architecture(repo_id: str, hf_token: Optional[str]):
    key = (repo_id.lower(), hf_cache_scan.token_fingerprint(hf_token))
    with _lookup_arch_lock:
        hit = _lookup_arch_cache.get(key)
    if hit is not None and hit[1] > time.monotonic():
        return True, hit[0]
    return False, None


_LOOKUP_HOST_TTL_S = 60.0
_lookup_host_streams: list = [None, 0.0]
_lookup_host_probe_lock = threading.Lock()


def _host_streams_lookup_tables() -> bool:
    with _lookup_host_probe_lock:
        return _probe_host_streams_lookup_tables()


def _probe_host_streams_lookup_tables() -> bool:
    now = time.monotonic()
    with _lookup_arch_lock:
        streams, expires = _lookup_host_streams
    if streams is not None and expires > now:
        return streams
    try:
        from routes.inference import get_llama_cpp_backend
        streams = bool(get_llama_cpp_backend().lookup_tables_stream_by_default())
    except Exception:  # noqa: BLE001 -- unknown: price the tables as resident
        streams = False
    with _lookup_arch_lock:
        _lookup_host_streams[:] = [streams, now + _LOOKUP_HOST_TTL_S]
    return streams


def _listing_lazy_mode() -> str:
    try:
        from core.inference.llama_cpp import _effective_lazy_mode
        from routes.inference import get_llama_cpp_backend

        flag = get_llama_cpp_backend().probe_server_capabilities().get("lazy_mode_flag")
        mode = _effective_lazy_mode(None, os.environ, flag = str(flag or "--lazy-mode"))
    except Exception:  # noqa: BLE001 -- unknown build: the default threshold
        return "auto"
    return "on" if mode == "on" else "auto"


def _lookup_remote_enabled() -> bool:
    return (os.environ.get(_LOOKUP_REMOTE_ENV) or "").strip().lower() not in (
        "0",
        "off",
        "false",
        "no",
    )


def _hub_repo_architecture(repo_id: str, hf_token: Optional[str]) -> Optional[str]:
    key = (repo_id.lower(), hf_cache_scan.token_fingerprint(hf_token))
    now = time.monotonic()
    with _lookup_arch_lock:
        hit = _lookup_arch_cache.get(key)
    if hit is not None and hit[1] > now:
        return hit[0]
    arch: Optional[str] = None
    ttl = _LOOKUP_ARCH_FAIL_TTL_S
    try:
        from huggingface_hub import HfApi

        info = HfApi().model_info(repo_id, expand = ["gguf"], token = hf_token or None, timeout = 5)
        gguf_meta = getattr(info, "gguf", None) or {}
        arch = str(gguf_meta.get("architecture") or "") or None
        ttl = _LOOKUP_ARCH_TTL_S
    except Exception as exc:  # noqa: BLE001 -- unknown arch: no remote reads
        logger.debug("lookup tables: no architecture for %s (%s)", repo_id, exc)
    with _lookup_arch_lock:
        _lookup_arch_cache[key] = (arch, now + ttl)
    return arch


def _seed_listing_architecture(repo_id: str, hf_token: Optional[str], info) -> Optional[str]:
    if info is None or not (hf_token is None or (isinstance(hf_token, str) and hf_token)):
        return None
    if str(getattr(info, "id", "") or "").lower() != repo_id.lower():
        return None
    gguf_meta = getattr(info, "gguf", None)
    if not isinstance(gguf_meta, dict) or not hub_model_info_from_token(info):
        return None
    arch = str(gguf_meta.get("architecture") or "") or None
    if arch is not None:
        key = (repo_id.lower(), hf_cache_scan.token_fingerprint(hf_token))
        with _lookup_arch_lock:
            _lookup_arch_cache[key] = (arch, time.monotonic() + _LOOKUP_ARCH_TTL_S)
    return arch


def _local_variant_gguf(
    answer: "VariantsAnswer",
    repo_id: str,
    variant,
    local_path: Optional[str] = None,
) -> Optional[str]:
    filename = str(variant.filename or "")
    sources = answer.variant_context_sources or {}
    candidates = [sources.get(str(variant.quant or "").lower())]
    roots = [repo_id] if is_local_path(repo_id) else []
    if answer.context_source:
        roots.append(answer.context_source)
    pinned = _snapshot_scope_for_request(repo_id, local_path)
    if pinned is not None:
        roots.append(str(pinned))
    for root in roots:
        path = Path(root).expanduser()
        candidates.append(str((path.parent if path.is_file() else path) / filename))
    for candidate in candidates:
        if candidate and os.path.isfile(candidate):
            return candidate
    if (
        variant.downloaded
        and answer.cache_authorized
        and not is_local_path(repo_id)
        and _is_valid_repo_id(repo_id)
    ):
        try:
            from huggingface_hub import try_to_load_from_cache

            repo_dir = _repo_cache_dir_for_request(repo_id, local_path)
            found = try_to_load_from_cache(repo_id, filename, cache_dir = str(repo_dir.parent))
            if isinstance(found, str) and os.path.isfile(found):
                return found
        except Exception:  # noqa: BLE001 -- not cached here
            return None
    return None


def _reused_variant_gguf(
    answer: "VariantsAnswer",
    repo_id: str,
    variant,
    local_path: Optional[str] = None,
) -> Optional[str]:
    """The GGUF a load reuses, else the row's own; a snapshot-pinned request loads from that snapshot only."""
    if (
        not is_local_path(repo_id)
        and _is_valid_repo_id(repo_id)
        and variant.quant
        and _snapshot_scope_for_request(repo_id, local_path) is None
    ):
        try:
            from core.inference.llama_cpp import cached_gguf_for_load
            path = cached_gguf_for_load(repo_id, str(variant.quant))
        except Exception:  # noqa: BLE001 -- fall back to the row's own file
            path = None
        if path:
            return path
    return _local_variant_gguf(answer, repo_id, variant, local_path)


def _remote_lookup_bytes(
    repo_id: str,
    filename: str,
    hf_token,
    identity,
    mode = "auto",
    known_arch: Optional[str] = None,
) -> int:
    from hub.utils.gguf_lookup_tables import remote_lookup_info
    return remote_lookup_info(
        repo_id, filename, hf_token, identity = identity, mode = mode, known_arch = known_arch
    )[1]


async def _with_lookup_tables(
    answer: "VariantsAnswer",
    repo_id: str,
    *,
    hf_token: Optional[str],
    offline: bool,
    prefer_local_cache: bool,
    local_path: Optional[str] = None,
    listing_info = None,
) -> "VariantsAnswer":
    try:
        from core.inference.lookup_tables import LAZY_READ_AUTO_MIN_BYTES
        from hub.utils.gguf_lookup_tables import (
            lazy_architecture,
            local_lookup_info,
            remote_cached,
        )

        variants = list(answer.response.variants or ())
        if not variants or not await _details_thread(_host_streams_lookup_tables):
            return answer
        mode = await _details_thread(_listing_lazy_mode)
        found: dict[int, int] = {}
        arch: Optional[str] = None
        unresolved = []
        for index, v in enumerate(variants):
            if not str(v.filename or "").lower().endswith(".gguf"):
                continue
            # An update's cached file is the old revision: online, read the published header.
            published = v.update_available and not offline and not prefer_local_cache
            path = (
                None
                if published and not is_local_path(repo_id)
                else await _details_thread(_local_variant_gguf, answer, repo_id, v, local_path)
            )
            if path:
                local_arch, table = await _details_thread(local_lookup_info, path, mode)
                # Only a lazy one speaks for the repo: a repo can hold several families.
                if lazy_architecture(local_arch):
                    arch = arch or local_arch
                if local_arch is not None:
                    found[index] = table
                    continue
            unresolved.append((index, v))
        remote_ok = (
            unresolved
            and not offline
            and not prefer_local_cache
            and _lookup_remote_enabled()
            and not is_local_path(repo_id)
            and _is_valid_repo_id(repo_id)
        )
        if remote_ok:
            # Its own try: a Hub failure must not drop the local answers above.
            try:
                deadline = asyncio.get_running_loop().time() + _LOOKUP_DEADLINE_S
                if arch is None:
                    known, arch = _cached_hub_repo_architecture(repo_id, hf_token)
                    if not known and (
                        mode == "on"
                        or any(
                            int(v.size_bytes or 0) > LAZY_READ_AUTO_MIN_BYTES
                            for _i, v in unresolved
                        )
                    ):
                        arch = _seed_listing_architecture(repo_id, hf_token, listing_info)
                        if arch is None:
                            arch = await _lookup_await_once(
                                (
                                    "arch",
                                    repo_id.lower(),
                                    hf_cache_scan.token_fingerprint(hf_token),
                                ),
                                deadline,
                                _hub_repo_architecture,
                                repo_id,
                                hf_token,
                            )
                if lazy_architecture(arch):
                    _fingerprint = hf_cache_scan.token_fingerprint(hf_token)
                    tasks = {}
                    for index, v in unresolved:
                        identity = int(v.size_bytes or 0)
                        if mode != "on" and 0 < identity <= LAZY_READ_AUTO_MIN_BYTES:
                            continue
                        cached = remote_cached(repo_id, v.filename, None, identity, mode = mode)
                        if cached is not None:
                            found[index] = cached[1]
                            continue
                        key = ("table", repo_id.lower(), v.filename, identity, mode, _fingerprint)
                        task = asyncio.ensure_future(
                            _lookup_await_once(
                                key,
                                deadline,
                                _remote_lookup_bytes,
                                repo_id,
                                v.filename,
                                hf_token,
                                identity,
                                mode,
                                arch,
                            )
                        )
                        tasks[task] = index
                    for task, value in zip(tasks, await asyncio.gather(*tasks)):
                        found[tasks[task]] = int(value or 0)
            except Exception as exc:  # noqa: BLE001 -- keep the local answers
                logger.debug("lookup tables: Hub reads skipped for %s (%s)", repo_id, exc)
        if not any(found.values()):
            return answer
        updated = [
            v.model_copy(update = {"lookup_table_bytes": int(found.get(i, 0) or 0)})
            if found.get(i)
            else v
            for i, v in enumerate(variants)
        ]
        return answer._replace(response = answer.response.model_copy(update = {"variants": updated}))
    except Exception as exc:  # noqa: BLE001 -- the listing never fails on this
        logger.debug("lookup tables: listing annotation skipped for %s (%s)", repo_id, exc)
        return answer


async def _with_single_file_engram(
    answer: "VariantsAnswer",
    repo_id: str,
    *,
    hf_token: Optional[str],
    offline: bool,
    prefer_local_cache: bool,
    local_path: Optional[str] = None,
) -> "VariantsAnswer":
    try:
        from core.inference.engram_tables import single_file_bundled_table
        from hub.utils.gguf_lookup_tables import local_lookup_info, remote_cached, shard_names

        response = answer.response
        details = list(response.engram_tables or ())
        tables = engram_tables((t.filename, int(t.size_bytes or 0)) for t in details)
        variants = list(response.variants)
        todo = [
            (index, v)
            for index, v in enumerate(variants)
            if not v.engram_precision
            and str(v.filename or "").lower().endswith(".gguf")
            and len(shard_names(str(v.filename))) == 1
        ]
        if not tables or not todo:
            return answer
        found: dict[int, int] = {}
        remote = []
        for index, v in todo:
            if v.downloaded:
                # The copy a load reuses may predate the header the pricing pass read.
                path = await _details_thread(_reused_variant_gguf, answer, repo_id, v, local_path)
                if path:
                    found[index] = (await _details_thread(local_lookup_info, path, "auto"))[1]
                    continue
            if int(v.lookup_table_bytes or 0) > 0:
                found[index] = int(v.lookup_table_bytes)
                continue
            path = await _details_thread(_local_variant_gguf, answer, repo_id, v, local_path)
            if path:
                found[index] = (await _details_thread(local_lookup_info, path, "auto"))[1]
                if found[index]:
                    continue
            remote.append((index, v))
        if (
            remote
            and not offline
            and not prefer_local_cache
            and _lookup_remote_enabled()
            and not is_local_path(repo_id)
            and _is_valid_repo_id(repo_id)
        ):
            deadline = asyncio.get_running_loop().time() + _LOOKUP_DEADLINE_S
            fingerprint = hf_cache_scan.token_fingerprint(hf_token)
            tasks = {}
            for index, v in remote:
                identity = int(v.size_bytes or 0)
                cached = remote_cached(repo_id, v.filename, None, identity, mode = "auto")
                if cached is not None:
                    found[index] = cached[1]
                    continue
                # The lookup-table pass's key, so an in-flight read of the same header is shared.
                key = ("table", repo_id.lower(), v.filename, identity, "auto", fingerprint)
                task = asyncio.ensure_future(
                    _lookup_await_once(
                        key,
                        deadline,
                        _remote_lookup_bytes,
                        repo_id,
                        v.filename,
                        hf_token,
                        identity,
                        "auto",
                    )
                )
                tasks[task] = index
            for task, value in zip(tasks, await asyncio.gather(*tasks)):
                found[tasks[task]] = int(value or 0)
        cached_tables = [t.precision for t in details if t.downloaded]
        own_by_quant: dict[str, str] = {}
        for index, table_bytes in found.items():
            table = single_file_bundled_table(table_bytes, tables)
            if table is None:
                continue
            v = variants[index]
            own = table.precision
            ready = [own, *(p for p in cached_tables if p != own)] if v.downloaded else []
            variants[index] = v.model_copy(update = {"engram_precision": own, "engram_ready": ready})
            own_by_quant[str(v.quant or "").lower()] = own
        if not own_by_quant:
            return answer
        if not offline and _is_valid_repo_id(repo_id):
            remembered = remembered_listing(repo_id)
            remember_listing(
                repo_id, tables, {**(remembered[1] if remembered else {}), **own_by_quant}
            )
        return answer._replace(response = response.model_copy(update = {"variants": variants}))
    except Exception as exc:  # noqa: BLE001 -- the listing never fails on this
        logger.debug("engram: single-file tables skipped for %s (%s)", repo_id, exc)
        return answer


_EXTRAS_WAIT_S = 1.0
_EXTRAS_KEEP_S = 60.0
_extras_inflight: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


# (repo, tables and split quants on disk) -> when to ask the Hub again; the answer may never name them all.
_SNAPSHOT_LISTED: "OrderedDict[tuple, float]" = OrderedDict()


def _snapshot_listed(state: tuple, retry_after: float) -> None:
    with _VARIANT_HASH_LOCK:
        _SNAPSHOT_LISTED[state] = time.monotonic() + retry_after
        while len(_SNAPSHOT_LISTED) > _VARIANT_HASH_MAX:
            _SNAPSHOT_LISTED.popitem(last = False)


def _repo_to_list_again(path: str, variants) -> Optional[tuple]:
    """(repo, state on disk) when the Hub has not been asked about that state yet."""
    from core.inference.engram_tables import repo_snapshots
    from hub.utils.gguf_lookup_tables import shard_names

    repo_id, snapshot = _hub_snapshot_of(path) or (None, None)
    if repo_id is None:
        return None
    # A load also takes a table from the repo's other snapshots.
    on_disk = {
        (f"{ENGRAM_FOLDER}/{table.name}", table.stat().st_size)
        for near in {*snapshot.parent.iterdir(), *repo_snapshots(repo_id)}
        for table in cached_engram_tables(near)
    }
    if not on_disk:
        return None
    tables, own_by_quant = remembered_listing(repo_id) or ((), {})
    split = {v.quant.lower() for v in variants if v.quant and len(shard_names(v.filename)) > 1}
    known = on_disk <= {(t.filename, t.size_bytes) for t in tables} and split <= own_by_quant.keys()
    state = (repo_id.lower(), frozenset(on_disk), frozenset(split))
    with _VARIANT_HASH_LOCK:
        asked = time.monotonic() < _SNAPSHOT_LISTED.get(state, 0.0)
    return None if known or asked else (repo_id, state)


async def _with_snapshot_engram(
    answer: "VariantsAnswer", path: str, hf_token: Optional[str]
) -> "VariantsAnswer":
    try:
        unknown = await _details_thread(_repo_to_list_again, path, answer.response.variants)
        if unknown is None:
            return answer
        repo_id, state = unknown
        _snapshot_listed(state, _HF_UPDATE_NEG_TTL)
        listed = await get_gguf_variants_answer(repo_id, hf_token = hf_token)
        # None without the Hub's file list; a complete download is "resolved" even then.
        if listed.response.drafter_kinds is not None:
            _snapshot_listed(state, float("inf"))
        cleared = [
            v.model_copy(update = {"engram_precision": None, "engram_ready": []})
            for v in answer.response.variants
        ]
        bare = answer.response.model_copy(update = {"engram_tables": [], "variants": cleared})
        response = await _details_thread(_with_remembered_engram, path, bare)
        return answer._replace(response = response)
    except Exception as exc:  # noqa: BLE001
        logger.debug("engram: tables of a cached snapshot skipped (%s)", type(exc).__name__)
        return answer


async def _with_engram_support(answer: "VariantsAnswer") -> "VariantsAnswer":
    if not answer.response.engram_tables:
        return answer
    supported = await _details_thread(_llama_loads_engram_tables)
    return answer._replace(
        response = answer.response.model_copy(update = {"engram_supported": supported})
    )


async def _extras_or_list(key: tuple, answer: "VariantsAnswer", extras) -> "VariantsAnswer":
    loop = asyncio.get_running_loop()
    inflight = _extras_inflight.setdefault(loop, {})
    base, task = inflight.get(key, (None, None))

    def _drop(finished: asyncio.Future) -> None:
        if inflight.get(key, (None, None))[1] is finished:
            inflight.pop(key, None)

    # Extras of an older list would bring its download states back.
    if task is None or base != answer.response:
        task = asyncio.ensure_future(extras())
        inflight[key] = (answer.response, task)

        def _finished(finished: asyncio.Future) -> None:
            if finished.cancelled() or finished.exception() is not None:
                _drop(finished)
            else:
                # Kept for the next ask: details slower than the wait would never arrive.
                loop.call_later(_EXTRAS_KEEP_S, _drop, finished)

        task.add_done_callback(_finished)
    done, _pending = await asyncio.wait({task}, timeout = _EXTRAS_WAIT_S)
    if task in done:
        _drop(task)
        if not task.cancelled() and task.exception() is None:
            return task.result()
    return answer._replace(
        response = answer.response.model_copy(update = {"extras_pending": task not in done})
    )


def _in_active_cache(repo_id: str, local_path: str) -> bool:
    """Compares names only: a caller's path is not opened before its access check."""
    from utils.hf_cache_settings import get_hf_cache_paths

    name = repo_cache_dir_name("model", repo_id).lower()
    try:
        local = Path(os.path.abspath(os.path.expanduser(local_path)))
        cache = get_hf_cache_paths().hub_cache
        roots = {os.path.normcase(p) for p in (os.path.abspath(cache), os.path.realpath(cache))}
    except (OSError, RuntimeError, ValueError):
        return False
    folder = next((p for p in (local, *local.parents) if p.name.lower() == name), None)
    return (
        folder is not None
        and os.path.normcase(folder.parent) in roots
        and local.parent.name != "snapshots"
    )


def _mark_task_defaults(repo_id: str, variants) -> None:
    from core.inference.video_gguf_default import h3_default_file

    names = [v.filename for v in variants]
    ready = [v.filename for v in variants if v.downloaded and not v.partial]
    picks = {h3_default_file(names, task, repo_id, ready) for task in ("fl2va", "ref2va")}
    for v in variants:
        v.task_default = v.filename in picks


async def get_gguf_variants_answer(
    repo_id: str,
    prefer_local_cache: bool = False,
    offline: bool = False,
    local_path: Optional[str] = None,
    hf_token: Optional[str] = None,
    include_cache_locations: bool = False,
) -> VariantsAnswer:
    access_options = {"offline": True} if offline else {}
    if local_path:
        if account_access.managed_account():
            await listing_thread(
                offline, account_access.require_model_access, local_path, **access_options
            )
    hf_token = account_access.account_hf_token(hf_token)
    from core.inference import audio_cpp_models as acm

    request = (repo_id, prefer_local_cache, offline, local_path, hf_token, include_cache_locations)
    # Umbrella and package-repo On Device rows send their row id as local_path.
    row_id = bool(local_path) and local_path.strip().lower() == (repo_id or "").strip().lower()
    umbrella = acm.is_umbrella_id(repo_id)
    whole_umbrella = is_audio_cpp_repo_id(repo_id)
    if whole_umbrella or not (umbrella or _is_valid_repo_id(repo_id or "")):
        return await _listed_variants_answer(*request)
    if not (umbrella or row_id or not local_path) and not await listing_thread(
        True, _in_active_cache, repo_id, local_path
    ):
        return await _listed_variants_answer(*request)
    generic = None
    if not umbrella and not await listing_thread(True, acm.is_audio_cpp_repo, repo_id):
        generic = await _listed_variants_answer(*request)
        if not generic.says_audio_cpp:
            return generic
    audio = await _audio_cpp_variants_answer(repo_id, hf_token, offline)
    if audio is not None and audio.mixed_model is None:
        return audio
    generic = generic or await _listed_variants_answer(*request)
    return (
        generic if audio is None else await listing_thread(True, _beside_audio_rows, generic, audio)
    )


async def _listed_variants_answer(repo_id: str, *request) -> VariantsAnswer:
    answer = await _scanned_variants_answer(repo_id, *request)
    rows = answer.response.variants
    if any(h3_partition(v.filename) for v in rows):
        await listing_thread(True, _mark_task_defaults, repo_id, rows)
    return answer


async def _scanned_variants_answer(
    repo_id: str,
    prefer_local_cache: bool = False,
    offline: bool = False,
    local_path: Optional[str] = None,
    hf_token: Optional[str] = None,
    include_cache_locations: bool = False,
) -> VariantsAnswer:
    access_options = {"offline": True} if offline else {}
    if account_access.managed_account():
        try:
            await listing_thread(
                offline, account_access.require_model_access, repo_id, **access_options
            )
        except HTTPException:
            # Before first download, a private repo needs own token; offline needs grant or public proof.
            if offline or not isinstance(hf_token, str) or not hf_token.strip():
                raise
            if is_local_path(repo_id) or not _is_valid_repo_id(repo_id):
                raise
            await listing_thread(
                False, account_access.authorize_download, repo_id, "model", hf_token
            )
    answered_from: list[Optional[str]] = [None]
    answered_locally = [False]
    # Read by the route before its own cache walk, which this listing does not cover.
    cache_authorized = [True]
    variant_context_sources: dict[str, str] = {}
    hub_listing = None
    hub_model_info: list = []
    locally_proven: list[Optional[frozenset]] = [None]

    def _compute(
        local_path: Optional[str] = local_path, *, repo_only: bool = False
    ) -> GgufVariantsResponse:
        nonlocal hub_listing
        repo_cache_dir = (
            None if is_local_path(repo_id) else _repo_cache_dir_for_request(repo_id, local_path)
        )
        hub_cache = repo_cache_dir.parent if repo_cache_dir is not None else None
        snapshot_scope = _snapshot_scope_for_request(repo_id, local_path)

        def _merge_when_the_repo_id_loads(response_repo_id, cached, root):
            """Searches all revisions only where the repo id is the load target."""
            variants, has_vision, complete, snapshot = cached
            if not complete:
                return cached
            try:
                from hub.utils.hf_cache_state import same_existing_path
                from utils.hf_cache_settings import get_hf_cache_paths

                repo_dir = snapshot.parent.parent
                if not same_existing_path(repo_dir.parent, get_hf_cache_paths().hub_cache):
                    return cached
                default_snapshot = hf_cache_scan.default_ref_snapshot(repo_dir)
                if default_snapshot is None or not same_existing_path(default_snapshot, snapshot):
                    return cached
            except (OSError, RuntimeError, ValueError):
                return cached
            return merge_sibling_snapshot_variants(response_repo_id, cached, root = root)

        def _local_response(
            response_repo_id: str,
            variants,
            has_vision: bool,
            complete = None,
            context_root: Optional[str] = None,
        ) -> GgufVariantsResponse:
            """None for complete treats all quants as ready; incomplete rows stay manageable."""

            def _downloaded(v) -> bool:
                return complete is None or not v.quant or v.quant in complete

            if context_root:
                # absolute, since detect_gguf_model answers absolute paths for a relative id
                root = Path(context_root).expanduser().absolute()
                source_root = root.parent if root.is_file() else root
                rows_by_legacy_key: dict[str, list] = {}
                for variant in variants:
                    if variant.quant and variant.filename:
                        rows_by_legacy_key.setdefault(
                            gguf_variant_key(variant.filename).lower(), []
                        ).append(variant)
                for rows in rows_by_legacy_key.values():
                    if len(rows) < 2:
                        continue
                    for variant in rows:
                        if not _downloaded(variant):
                            continue
                        source = source_root / variant.filename
                        if source.is_file():
                            variant_context_sources[variant.quant.lower()] = str(source)

            ready = [v for v in variants if _downloaded(v)]
            default_variant = _default_variant_key(ready or variants, repo_id)
            if context_root:
                if any(len(rows) > 1 for rows in rows_by_legacy_key.values()):
                    try:
                        from utils.models.model_config import detect_gguf_model

                        detected = detect_gguf_model(str(root))
                        relative = (
                            Path(detected).relative_to(source_root).as_posix() if detected else None
                        )
                        preferred = next(
                            (v for v in ready or variants if v.quant == default_variant), None
                        )
                        preferred_group = (
                            gguf_variant_key(preferred.filename).lower() if preferred else None
                        )
                        # detection only breaks ties between builds of the preferred quant
                        selected = next(
                            (
                                variant
                                for variant in ready or variants
                                if variant.filename == relative
                                and gguf_variant_key(variant.filename).lower() == preferred_group
                                and len(rows_by_legacy_key.get(preferred_group, [])) > 1
                            ),
                            None,
                        )
                        # the loader-detected row only wins inside the bare id's default scope
                        if (
                            selected is not None
                            and selected.filename
                            in _default_variant_candidates(ready or variants, repo_id)
                        ):
                            default_variant = selected.quant
                    except (OSError, RuntimeError, ValueError):
                        pass

            return GgufVariantsResponse(
                repo_id = response_repo_id,
                variants = [
                    GgufVariantDetail(
                        filename = v.filename,
                        quant = v.quant,
                        display_label = v.display_label,
                        size_bytes = v.size_bytes,
                        download_size_bytes = v.size_bytes,
                        download_remaining_bytes = (
                            None
                            if _downloaded(v)
                            else variant_remaining_bytes_from_state(
                                response_repo_id, v.quant, repo_cache_dir
                            )
                        ),
                        downloaded = _downloaded(v),
                        partial = not _downloaded(v),
                        dependency_key = _variant_dependency_key(response_repo_id, v.filename),
                    )
                    for v in variants
                ],
                has_vision = has_vision,
                default_variant = default_variant,
            )

        def _partial_local_response(
            response_repo_id: str, variants, has_vision: bool
        ) -> GgufVariantsResponse:
            default_variant = _default_variant_key(variants, repo_id)
            return GgufVariantsResponse(
                repo_id = response_repo_id,
                variants = [
                    GgufVariantDetail(
                        filename = v.filename,
                        quant = v.quant,
                        display_label = v.display_label,
                        size_bytes = v.size_bytes,
                        download_size_bytes = v.download_size_bytes or v.size_bytes,
                        download_remaining_bytes = variant_remaining_bytes_from_state(
                            response_repo_id,
                            v.quant,
                            repo_cache_dir,
                        ),
                        downloaded = False,
                        partial = True,
                        partial_transport = _partial_transport_for_variant(
                            response_repo_id,
                            v.quant,
                            repo_cache_dir,
                        ),
                        partial_resumable = _partial_resumable_for_variant(
                            response_repo_id,
                            v.quant,
                            repo_cache_dir,
                        ),
                        dependency_key = _variant_dependency_key(response_repo_id, v.filename),
                    )
                    for v in variants
                ],
                has_vision = has_vision,
                default_variant = default_variant,
            )

        def _with_state_partials(
            response: GgufVariantsResponse, snapshot_dir: Optional[Path]
        ) -> GgufVariantsResponse:
            """A cancel marker stays authoritative until cleared."""
            state = _quants_from_state(repo_id, hub_cache)
            if state is None:
                return response

            state_by_quant = {v.quant.lower(): v for v in state[0] if v.quant}
            listed: set[str] = set()
            variants: list[GgufVariantDetail] = []
            changed = False
            repo_signal_applies = hf_cache_scan.repo_signal_applies_to_snapshot(
                repo_cache_dir,
                snapshot_dir,
            )
            complete_here = (
                {quant.lower() for quant in (_complete_quants_under(str(snapshot_dir)) or ())}
                if snapshot_dir is not None
                else set()
            )

            for detail in response.variants:
                key = detail.quant.lower() if detail.quant else ""
                if key:
                    listed.add(key)
                state_variant = state_by_quant.get(key)
                if state_variant is None:
                    variants.append(detail)
                    continue
                try:
                    is_partial = hf_cache_scan.is_variant_partial(
                        repo_id,
                        detail.quant,
                        snapshot_dir,
                        repo_cache_dir = repo_cache_dir,
                        # a ready row absent here comes from a complete sibling snapshot.
                        repo_signal_applies = (
                            repo_signal_applies if key in complete_here else not detail.downloaded
                        ),
                    ) and not hf_cache_scan.whole_recorded_copy(
                        repo_id, detail.quant, repo_cache_dir, snapshot_scope
                    )
                except Exception as e:
                    logger.warning(
                        "State-based partial check failed for %s/%s: %s",
                        repo_id,
                        detail.quant,
                        e,
                    )
                    variants.append(detail)
                    continue
                if not is_partial:
                    variants.append(detail)
                    continue

                state_download_size = int(
                    state_variant.download_size_bytes or state_variant.size_bytes or 0
                )
                detail = detail.model_copy(
                    update = {
                        "download_size_bytes": (
                            state_download_size
                            if state_download_size > 0
                            else detail.download_size_bytes
                        ),
                        "download_remaining_bytes": variant_remaining_bytes_from_state(
                            repo_id,
                            detail.quant,
                            repo_cache_dir,
                        ),
                        "downloaded": False,
                        "partial": True,
                        "partial_transport": _partial_transport_for_variant(
                            repo_id,
                            detail.quant,
                            repo_cache_dir,
                        ),
                        "partial_resumable": _partial_resumable_for_variant(
                            repo_id,
                            detail.quant,
                            repo_cache_dir,
                        ),
                    }
                )
                changed = True
                variants.append(detail)

            extra = [
                GgufVariantDetail(
                    filename = v.filename,
                    quant = v.quant,
                    display_label = v.display_label,
                    size_bytes = v.size_bytes,
                    download_size_bytes = v.download_size_bytes or v.size_bytes,
                    download_remaining_bytes = variant_remaining_bytes_from_state(
                        repo_id,
                        v.quant,
                        repo_cache_dir,
                    ),
                    downloaded = False,
                    partial = True,
                    partial_transport = _partial_transport_for_variant(
                        repo_id, v.quant, repo_cache_dir
                    ),
                    partial_resumable = _partial_resumable_for_variant(
                        repo_id, v.quant, repo_cache_dir
                    ),
                    dependency_key = _variant_dependency_key(repo_id, v.filename),
                )
                for v in state[0]
                if v.quant and v.quant.lower() not in listed
            ]
            if not (changed or extra):
                return response
            variants.extend(extra)
            ready = [v for v in variants if v.downloaded and not v.partial]
            default_variant = _default_variant_key(ready or variants, repo_id)
            return response.model_copy(
                update = {
                    "variants": variants,
                    "default_variant": default_variant,
                }
            )

        # normalize once so discovery and loading classify relative, WSL, and direct GGUF paths alike
        local_id = _loader_normalize_path(repo_id) if is_local_path(repo_id) else repo_id
        local_target = None
        try:
            probe = Path(local_id).expanduser()
            # Same rule as the loader: a cancelled `hf download --local-dir <repo id>` folder is not the model.
            if is_local_path(repo_id) or (
                not repo_only and probe.exists() and not is_unfinished_hf_local_dir(repo_id)
            ):
                local_target = probe
        except OSError:
            local_target = None
        if local_target is not None:
            variants, has_vision = list_local_gguf_variants(local_id)
            if local_target.is_file():
                # The loader opens this file for any variant; match by family, as splits list the first shard.
                target_family = gguf_variant_family(local_target.name).lower()
                chosen = next(
                    (
                        v
                        for v in variants
                        if gguf_variant_family(Path(v.filename).name).lower() == target_family
                    ),
                    None,
                )
                if chosen is not None:
                    chosen_key = gguf_variant_key(chosen.filename).lower()
                    variants = [
                        v
                        for v in variants
                        if v is chosen or gguf_variant_key(v.filename).lower() != chosen_key
                    ]
            # A scan-torn quant is still ready if the resolver's file for this path opens.
            complete = _complete_with_servable(local_id, _complete_quants_under(local_id), variants)
            if (
                not variants
                and local_target.is_file()
                and local_target.suffix.lower() == ".gguf"
                and _direct_gguf_loads(local_target)
            ):
                # detect_gguf_model still loads an unmarked-parent .gguf the dir scan skips.
                try:
                    size = local_target.stat().st_size
                except OSError:
                    size = 0
                # Load resolver's extractor; the hub one differs on F16-checkpoint-Q4_K_M.
                from utils.models.model_config import _extract_quant_label

                variants = [
                    GgufVariantInfo(
                        filename = local_target.name,
                        quant = _extract_quant_label(
                            f"{local_target.parent.name}/{local_target.name}"
                        ),
                        size_bytes = size,
                    )
                ]
                # Shard scan resolves to the marked parent; ask an unmarked file directly.
                complete = None if size > 0 and _direct_gguf_split_is_whole(local_target) else set()
            answered_from[0] = repo_id
            answered_locally[0] = True
            return _local_response(
                repo_id, variants, has_vision, complete, context_root = local_id
            ).model_copy(
                update = {
                    "resolved_locally": True,
                    "loadable_variants": _loadable_variants(local_id, variants),
                    "loadable": _loads_without_variant(local_id),
                }
            )

        if not _is_valid_repo_id(repo_id):
            raise HTTPException(status_code = 400, detail = f"Invalid repo_id: {repo_id!r}")

        # Gate cache reads; is_cached=True because a narrower predicate would read the withheld cache.
        cache_reads_authorized = not hub_cached_read_refused(
            hf_token, repo_id = repo_id, is_cached = lambda: True, offline = bool(offline)
        )

        def _locally_resolved(
            response: GgufVariantsResponse, snapshot: Optional[Path]
        ) -> GgufVariantsResponse:
            if snapshot is None or response.dependencies_resolved:
                return response
            from hub.utils.gguf_sources import (
                cached_gguf_manifest_complete,
                cached_gguf_source_partial,
            )

            downloaded = [v for v in response.variants if v.downloaded]
            if not downloaded or any(v.partial for v in downloaded):
                return response
            proven = set()
            for v in downloaded:
                if not v.quant or not v.filename:
                    return response
                try:
                    if not (snapshot / v.filename).is_file():
                        return response
                    if cached_gguf_source_partial(response.repo_id, v.quant, snapshot):
                        return response
                    if not cached_gguf_manifest_complete(response.repo_id, v.quant, snapshot):
                        return response
                    requirement = _variant_requirement_last_known(
                        _variant_hash_cache_key(response.repo_id, v.quant, hf_token)
                    )
                    if requirement is None and _variant_requirement_may_be_forgotten():
                        return response
                    for expected in requirement.expected_files if requirement is not None else ():
                        target = snapshot / expected.path
                        if not target.is_file() or (
                            expected.size and target.stat().st_size != expected.size
                        ):
                            return response
                except (OSError, RuntimeError, ValueError):
                    return response
                proven.add((v.quant.lower(), v.filename))
            locally_proven[0] = frozenset(proven)
            return response.model_copy(update = {"dependencies_resolved": True})

        def _scoped_local_response():
            if snapshot_scope is None or not cache_reads_authorized:
                return None
            variants, has_vision = list_local_gguf_variants(str(snapshot_scope))
            if not (variants or has_vision):
                return None
            answered_from[0] = str(snapshot_scope)
            return _with_state_partials(
                _local_response(
                    repo_id, variants, has_vision, _complete_quants_under(str(snapshot_scope))
                ),
                snapshot_scope,
            )

        local_only = prefer_local_cache or offline
        if local_only:
            scoped_response = _scoped_local_response()
            if scoped_response is not None:
                return (
                    _locally_resolved(scoped_response, snapshot_scope)
                    if offline
                    else scoped_response
                )
            cached = (
                select_gguf_cache_snapshot(repo_id, root = hub_cache)
                if cache_reads_authorized
                else None
            )
            if cached is not None:
                variants, has_vision, complete, snapshot = _merge_when_the_repo_id_loads(
                    repo_id, cached, hub_cache
                )
                # Name the answering snapshot so context length reads from the same revision.
                answered_from[0] = str(snapshot)
                # Torn quants stay listed for management, but not ready.
                response = _with_state_partials(
                    _local_response(repo_id, variants, has_vision, complete),
                    snapshot,
                )
                return _locally_resolved(response, snapshot) if offline else response
            if local_path and is_local_path(local_path):
                # named Hub snapshots remain cache reads during filesystem fallback
                cached_ref = cached_repo_ref_for_path(local_path)
                if cached_ref is not None and hub_cached_read_refused(
                    hf_token,
                    repo_id = cached_ref[0],
                    repo_type = cached_ref[1],
                    is_cached = lambda: True,
                    offline = bool(offline),
                ):
                    raise HTTPException(status_code = 404, detail = "Model not found")
                variants, has_vision = list_local_gguf_variants(local_path)
                if variants or has_vision:
                    answered_from[0] = local_path
                    complete = _complete_with_servable(
                        local_path, _complete_quants_under(local_path), variants
                    )
                    return _local_response(
                        repo_id, variants, has_vision, complete, context_root = local_path
                    )
            partial = _quants_from_state(repo_id, hub_cache) if cache_reads_authorized else None
            if partial is not None:
                variants, has_vision = partial
                return _partial_local_response(repo_id, variants, has_vision)
            if local_path and offline:
                return GgufVariantsResponse(
                    repo_id = repo_id,
                    variants = [],
                    has_vision = False,
                    default_variant = None,
                )
            if offline:
                raise HTTPException(
                    status_code = 404,
                    detail = "No cached GGUF variants available while offline.",
                )

        def _cache_fallback_response():
            if not cache_reads_authorized:
                # An unauthorized caller whose Hub call failed gets that failure, not the cache.
                return None
            scoped_response = _scoped_local_response()
            if scoped_response is not None:
                return _locally_resolved(scoped_response, snapshot_scope)
            cached = select_gguf_cache_snapshot(repo_id, root = hub_cache)
            if cached is not None:
                variants, has_vision, complete, snapshot = _merge_when_the_repo_id_loads(
                    repo_id, cached, hub_cache
                )
                answered_from[0] = str(snapshot)
                # An unreachable Hub leaves resumes nowhere to surface, so keep state partials.
                return _locally_resolved(
                    _with_state_partials(
                        _local_response(repo_id, variants, has_vision, complete),
                        snapshot,
                    ),
                    snapshot,
                )
            partial = _quants_from_state(repo_id, hub_cache)
            if partial is not None:
                variants, has_vision = partial
                return _partial_local_response(repo_id, variants, has_vision)
            return None

        try:
            if hub_listing is None:
                sink_token = HUB_MODEL_INFO_SINK.set(hub_model_info)
                try:
                    hub_listing = list_gguf_variants(repo_id, hf_token = hf_token)
                finally:
                    HUB_MODEL_INFO_SINK.reset(sink_token)
            variants, has_vision, siblings = hub_listing
        except Exception:
            # Ungated: _cache_fallback_response already refuses an unauthorized caller.
            fallback = _cache_fallback_response()
            if fallback is not None:
                return fallback
            raise

        if siblings is None:
            if not cache_reads_authorized:
                # falling through would expose the first cache answer despite rejecting the second read
                raise HTTPException(
                    status_code = 404,
                    detail = "No GGUF variants available without Hub authorization.",
                )
            fallback = _cache_fallback_response()
            if fallback is not None:
                return fallback

        default_variant = _default_variant_key(variants, repo_id)

        cached_snapshots: list[tuple[dict[str, int], dict[str, int]]] = []
        cached_snapshot_paths: list[Path] = []
        # public listings do not authorize exposing a caller's cached download and partial state
        if _is_valid_repo_id(repo_id) and cache_reads_authorized:
            scoped_snapshots = (
                [snapshot_scope]
                if snapshot_scope is not None
                else iter_hf_cache_snapshots(repo_id, root = hub_cache)
            )
            for snap in scoped_snapshots:
                try:
                    gguf_paths = list(_iter_gguf_paths(snap))
                except (OSError, RuntimeError, ValueError) as e:
                    logger.debug("Skipping GGUF cache snapshot %s: %s", snap, e)
                    continue
                by_filename: dict[str, int] = {}
                by_quant: dict[str, int] = {}
                for f in gguf_paths:
                    try:
                        rel = f.relative_to(snap).as_posix()
                        size = f.stat().st_size
                    except (OSError, RuntimeError, ValueError) as e:
                        logger.debug("Skipping GGUF cache file %s: %s", f, e)
                        continue
                    key = rel.lower()
                    by_filename[key] = max(by_filename.get(key, 0), size)
                    if (
                        _is_mmproj_filename(f.name)
                        or _is_mtp_drafter_path(rel)
                        or _is_imatrix_filename(f.name)
                        or is_ideogram4_unconditional_gguf(repo_id, rel, local_path = f)
                    ):
                        continue
                    q = gguf_variant_key(rel)
                    if is_big_endian_gguf_path(rel, extract_quant_label(rel)):
                        continue
                    q = q.lower()
                    by_quant[q] = by_quant.get(q, 0) + size
                # Standalone Engram tables are not .gguf, so the walk above skips them.
                for f in cached_engram_tables(snap):
                    try:
                        by_filename[f.relative_to(snap).as_posix().lower()] = f.stat().st_size
                    except (OSError, RuntimeError, ValueError):
                        continue
                if by_filename or by_quant:
                    cached_snapshots.append((by_filename, by_quant))
                    cached_snapshot_paths.append(snap)

        requirements_by_quant = {
            v.quant.lower(): _variant_requirement_cache_get(
                _variant_hash_cache_key(repo_id, v.quant, hf_token)
            )
            for v in variants
        }
        if any(req is None for req in requirements_by_quant.values()):
            fetched_requirements = _gguf_all_variant_requirements(
                repo_id, hf_token, siblings = siblings
            )
            for v in variants:
                key = v.quant.lower()
                if requirements_by_quant.get(key) is None:
                    requirements_by_quant[key] = fetched_requirements.get(key)

        def _filenames_cached_in_snapshot(
            by_filename: dict[str, int], filenames: frozenset[str], expected_size: int
        ) -> bool:
            if not filenames:
                return False
            wanted = [name.lower() for name in filenames]
            cached = 0
            for name in wanted:
                size = by_filename.get(name)
                if size is None:
                    return False
                cached += size
            return expected_size <= 0 or cached >= expected_size * 0.99

        def _filenames_cached(filenames: frozenset[str], expected_size: int) -> bool:
            return any(
                _filenames_cached_in_snapshot(by_filename, filenames, expected_size)
                for by_filename, _by_quant in cached_snapshots
            )

        def _any_mmproj_cached(filenames: frozenset[str]) -> bool:
            if any(
                by_filename.get(name.lower()) is not None
                for by_filename, _by_quant in cached_snapshots
                for name in filenames
            ):
                return True
            return any(
                _is_mmproj_filename(name.rsplit("/", 1)[-1])
                for by_filename, _by_quant in cached_snapshots
                for name in by_filename
            )

        def _non_mmproj_companions(requirement: Optional[_GgufVariantRequirement]) -> tuple:
            if requirement is None:
                return ()
            return tuple(
                file
                for file in requirement.expected_files
                if _is_mtp_drafter_path(file.path) and not _is_mmproj_filename(file.path)
            )

        def _snapshot_has_companions(by_filename: dict[str, int], companions: tuple) -> bool:
            return all(
                _filenames_cached_in_snapshot(
                    by_filename,
                    frozenset({file.path}),
                    max(0, int(file.size or 0)),
                )
                for file in companions
            )

        def _main_and_companions_ready(requirement: _GgufVariantRequirement) -> bool:
            companions = _non_mmproj_companions(requirement)
            return any(
                _filenames_cached_in_snapshot(
                    by_filename,
                    requirement.main_filenames,
                    requirement.main_size_bytes,
                )
                and _snapshot_has_companions(by_filename, companions)
                for by_filename, _by_quant in cached_snapshots
            )

        def _quant_and_companions_ready(quant: str, size_bytes: int, companions: tuple) -> bool:
            if size_bytes <= 0:
                return False
            return any(
                by_quant.get(quant, 0) >= size_bytes * 0.99
                and _snapshot_has_companions(by_filename, companions)
                for by_filename, by_quant in cached_snapshots
            )

        def _pending_drafter(requirement: Optional[_GgufVariantRequirement], quant: str):
            if requirement is None:
                return None
            for by_filename, _by_quant in cached_snapshots:
                if not _filenames_cached_in_snapshot(
                    by_filename, requirement.main_filenames, requirement.main_size_bytes
                ):
                    continue
                missing = tuple(
                    file
                    for file in _non_mmproj_companions(requirement)
                    if not _filenames_cached_in_snapshot(
                        by_filename, frozenset({file.path}), max(0, int(file.size or 0))
                    )
                )
                if len(missing) != 1:
                    continue
                local_blobs = local_blobs_by_quant.get(quant.lower(), {})
                for expected in requirement.expected_files:
                    if expected.path == missing[0].path:
                        continue
                    if not _filenames_cached_in_snapshot(
                        by_filename, frozenset({expected.path}), expected.size
                    ):
                        break
                    # Only subtract files the worker can reuse at the planned revision.
                    identities = local_blobs.get(expected.path.replace("\\", "/"), set())
                    if (
                        expected.sha256
                        and expected.sha256 not in identities
                        and not _size_identity_matches(identities, expected.size)
                    ):
                        break
                else:
                    return missing[0]
            return None

        def _is_fully_downloaded(variant) -> bool:
            quant = variant.quant.lower()
            requirement = requirements_by_quant.get(quant)
            # Non-mmproj drafters must be present, else the loader fetches gigabytes with no Downloads row.
            companions = _non_mmproj_companions(requirement)
            if (
                requirement is not None
                and _main_and_companions_ready(requirement)
                and (
                    not requirement.mmproj_filenames
                    or _any_mmproj_cached(requirement.mmproj_filenames)
                )
            ):
                return True
            # Byte fallback stops a filename mismatch demoting a present quant.
            if not _quant_and_companions_ready(quant, variant.size_bytes, companions):
                return False
            if (
                requirement is not None
                and requirement.mmproj_filenames
                and not _any_mmproj_cached(requirement.mmproj_filenames)
            ):
                return False
            return True

        partial_quants: set[str] = set()
        partial_quant_transports: dict[str, Optional[str]] = {}
        # Registry, markers and manifests read the operator's disk too: same authorization.
        partial_scan_variants = variants if cache_reads_authorized else ()
        incomplete_hashes: set = set()
        if cache_reads_authorized:
            try:
                incomplete_hashes = download_registry.incomplete_blob_hashes(
                    "model",
                    repo_id,
                    active_only = True,
                    root = hub_cache,
                )
            except Exception as e:
                logger.warning(f"Failed to compute partial GGUF variants for {repo_id}: {e}")
                incomplete_hashes = set()
        scan_snapshot_dir = snapshot_scope or hf_cache_scan.resolve_snapshot_dir_for_scan(
            "model",
            repo_id,
            repo_cache_dir,
        )
        # A marker or manifest carries no revision, so attribute it like the inventory row.
        repo_signal_applies = hf_cache_scan.repo_signal_applies_to_snapshot(
            repo_cache_dir, scan_snapshot_dir
        )
        # A quant this snapshot lacks stays the cancelled download (keeps resume/delete).
        excused_quants = (
            frozenset()
            if repo_signal_applies or scan_snapshot_dir is None
            else frozenset(
                q.lower() for q in (_complete_quants_under(str(scan_snapshot_dir)) or ())
            )
        )

        def _repo_signals_apply_to(quant: str) -> bool:
            return repo_signal_applies or quant.lower() not in excused_quants

        for variant in partial_scan_variants:
            try:
                requirement = requirements_by_quant.get(variant.quant.lower())
                variant_hashes = requirement.main_hashes if requirement is not None else None
                if variant_hashes is None and incomplete_hashes:
                    variant_hashes = gguf_variant_blob_hashes(
                        repo_id,
                        variant.quant,
                        hf_token,
                        include_companions = False,
                        repo_cache_dir = repo_cache_dir,
                    )
                if hf_cache_scan.is_variant_partial(
                    repo_id,
                    variant.quant,
                    scan_snapshot_dir,
                    incomplete_blob_hashes = incomplete_hashes,
                    variant_blob_hashes = variant_hashes,
                    repo_cache_dir = repo_cache_dir,
                    repo_signal_applies = _repo_signals_apply_to(variant.quant),
                ):
                    partial_quants.add(variant.quant)
                    partial_quant_transports[variant.quant] = _partial_transport_for_variant(
                        repo_id,
                        variant.quant,
                        repo_cache_dir,
                    )
            except Exception as e:
                logger.warning(
                    f"Manifest-based partial check failed for " f"{repo_id}/{variant.quant}: {e}"
                )
        # A pinned snapshot is not judged by a newer attempt's blobs.
        if incomplete_hashes:
            for variant in partial_scan_variants:
                requirement = requirements_by_quant.get(variant.quant.lower())
                if requirement is None or not _repo_signals_apply_to(variant.quant):
                    continue
                if (
                    (requirement.mmproj_hashes | requirement.companion_hashes) & incomplete_hashes
                ) and _filenames_cached(
                    requirement.main_filenames,
                    requirement.main_size_bytes,
                ):
                    partial_quants.add(variant.quant)
                    partial_quant_transports.setdefault(
                        variant.quant,
                        _partial_transport_for_variant(
                            repo_id,
                            variant.quant,
                            repo_cache_dir,
                        ),
                    )

        local_blobs_by_quant = (
            _local_main_gguf_blobs_by_quant(repo_id, repo_cache_dir, hf_token)
            if cache_reads_authorized
            else {}
        )
        alternates = (
            repo_alternate_blobs(repo_id, hf_token, siblings) if local_blobs_by_quant else {}
        )

        def _engram_ready(
            requirement: Optional[_GgufVariantRequirement], downloaded: bool
        ) -> list[str]:
            own = requirement.engram_precision if requirement is not None else None
            if own is None:
                return []
            ready = [own] if downloaded else []
            shard = requirement.engram_shard
            rest = frozenset(name for name in requirement.main_filenames if name != shard.path)
            companions = _non_mmproj_companions(requirement)
            backbone = any(
                _filenames_cached_in_snapshot(
                    by_filename, rest, requirement.main_size_bytes - int(shard.size or 0)
                )
                and _snapshot_has_companions(by_filename, companions)
                for by_filename, _by_quant in cached_snapshots
            ) and (
                not requirement.mmproj_filenames or _any_mmproj_cached(requirement.mmproj_filenames)
            )
            if backbone:
                ready += [
                    precision
                    for table in requirement.engram_tables
                    if (precision := engram_table_precision(table.path)) != own
                    and _table_cached(table.path, int(table.size or 0))
                ]
            return ready

        def _table_cached(table_path: str, size: int) -> bool:
            if _filenames_cached(frozenset({table_path}), size):
                return True
            precision = (engram_table_precision(table_path) or "").upper()
            return size > 0 and any(
                r is not None
                and r.engram_shard is not None
                and (r.engram_precision or "").upper() == precision
                and int(r.engram_shard.size or 0) == size
                and any(
                    by_filename.get(r.engram_shard.path.lower()) == size
                    for by_filename, _by_quant in cached_snapshots
                )
                for r in requirements_by_quant.values()
            )

        def _has_previous_download(
            quant: str, requirement: Optional[_GgufVariantRequirement]
        ) -> bool:
            if requirement is None or not requirement.main_filenames:
                return False
            from hub.utils.gguf_sources import cached_gguf_manifest_complete

            # Not today's drafters: the manifest check below holds the ones this revision had.
            for snap, (files, _) in zip(cached_snapshot_paths, cached_snapshots):
                if requirement.mmproj_filenames and not _any_mmproj_cached(
                    requirement.mmproj_filenames
                ):
                    continue
                # Copies lack a blob hash, so they need the old revision's manifest and sizes.
                try:
                    snapshot_dir = snap.resolve(strict = True)
                    blobs_dir = (snap.parent.parent / "blobs").resolve()
                    copied_sizes = None
                    for name in requirement.main_filenames:
                        cached = snap / name
                        blob = cached.resolve(strict = True)
                        size = files.get(name.lower(), 0)
                        if (
                            size < 24
                            or not blob.is_file()
                            or not file_contents_available_locally(blob)
                        ):
                            break
                        if cached.is_symlink():
                            # Hub >= 1.32 links repo blobs on to the shared <cache>/blobs/<xx>/<hash>.
                            repo_blob = Path(os.path.normpath(cached.parent / os.readlink(cached)))
                            shared = blob.parent.parent == blobs_dir.parent.parent / "blobs" and (
                                blob.parent.name == blob.name[:2]
                            )
                            if (
                                repo_blob.parent.resolve() != blobs_dir
                                or re.fullmatch(r"[0-9a-f]{64}", repo_blob.name) is None
                                or re.fullmatch(r"[0-9a-f]{64}", blob.name) is None
                                or (blob.parent != blobs_dir and not shared)
                            ):
                                break
                        else:
                            if copied_sizes is None:
                                manifest = download_manifest.read_manifest(
                                    "model", repo_id, quant, hub_cache = snap.parent.parent.parent
                                )
                                if (
                                    manifest is None
                                    or manifest.commit_hash != snap.name
                                    or not download_manifest.verify_against_disk(manifest, snap).ok
                                ):
                                    break
                                copied_sizes = {
                                    expected.path: expected.size
                                    for expected in manifest.expected_files
                                }
                            if (
                                not blob.is_relative_to(snapshot_dir)
                                or copied_sizes.get(name) != size
                            ):
                                break
                        with blob.open("rb") as model_file:
                            if model_file.read(4) != b"GGUF":
                                break
                    else:
                        if cached_gguf_manifest_complete(repo_id, quant, snap):
                            return True
                except (OSError, RuntimeError, ValueError):
                    continue
            return False

        # A complete main with an unstarted companion gives no partial signal; keep it visible.
        for variant in partial_scan_variants:
            if variant.quant in partial_quants:
                continue
            requirement = requirements_by_quant.get(variant.quant.lower())
            if requirement is None or _is_fully_downloaded(variant):
                continue
            # A finished copy of a revision changed upstream is out of date, not partial.
            if _variant_update_available_from_requirement(
                local_blobs_by_quant.get(variant.quant.lower(), {}),
                requirement,
                variant.quant,
                alternates,
                missing_is_update = False,
            ) and _has_previous_download(variant.quant, requirement):
                continue
            if not (
                _filenames_cached(requirement.main_filenames, requirement.main_size_bytes)
                or _quant_and_companions_ready(variant.quant.lower(), variant.size_bytes, ())
            ):
                continue
            partial_quants.add(variant.quant)
            partial_quant_transports.setdefault(
                variant.quant,
                _partial_transport_for_variant(
                    repo_id,
                    variant.quant,
                    repo_cache_dir,
                ),
            )

        # The signals above describe a stopped update; the copy it was replacing may still be whole.
        kept_blobs: dict[str, dict[str, set[str]]] = {}
        for variant in partial_scan_variants:
            key = variant.quant.lower()
            requirement = requirements_by_quant.get(key)
            if variant.quant not in partial_quants or requirement is None:
                continue
            copy = hf_cache_scan.whole_recorded_copy(
                repo_id, variant.quant, repo_cache_dir, snapshot_scope
            )
            if copy is None:
                continue
            ready = _is_fully_downloaded(variant)
            blobs = local_blobs_by_quant.get(key, {})
            if not ready or any(
                file.sha256 and file.sha256 not in blobs.get(file.path, ())
                for file in requirement.expected_files
            ):
                on_disk = _local_main_gguf_blobs_by_quant(
                    repo_id, repo_cache_dir, hf_token, commit = copy.commit_hash
                )
                recorded = {f.path: {f.sha256} for f in copy.expected_files if f.sha256}
                blobs = {**on_disk.get(key, {}), **recorded}
            # An update that only adds a companion still asks for it, as it did before it started.
            if (
                ready
                or not requirement.main_filenames <= blobs.keys()
                or _variant_update_available_from_requirement(
                    blobs, requirement, variant.quant, alternates, missing_is_update = False
                )
            ):
                kept_blobs[key] = blobs
                partial_quants.discard(variant.quant)
                partial_quant_transports.pop(variant.quant, None)

        hf_update_requirements = (
            _hf_update_requirements(repo_id)
            if local_blobs_by_quant and not (prefer_local_cache or offline)
            else None
        )

        shared_files = (
            {}
            if prefer_local_cache or offline
            else shared_expected_files(
                repo_id,
                [f for r in requirements_by_quant.values() if r for f in r.expected_files],
                hf_token,
                hub_cache,
            )
        )

        tables_here = (
            set()
            if prefer_local_cache
            or offline
            or not cache_reads_authorized
            or not delta_enabled()
            or not any(r and r.engram_shard for r in requirements_by_quant.values())
            else _tables_to_copy(repo_id, hub_cache)
        )

        def _table_bytes_here(requirement: Optional[_GgufVariantRequirement]) -> int:
            """The quant's own table is on this PC under another name: a download copies it."""
            shard = requirement.engram_shard if requirement is not None else None
            size = int(shard.size or 0) if shard is not None else 0
            if not size or shard.path in shared_files:
                return 0
            # F16 and BF16 tables have the same size.
            return (
                size if (size, (requirement.engram_precision or "").upper()) in tables_here else 0
            )

        def _variant_detail(v) -> GgufVariantDetail:
            is_partial = v.quant in partial_quants
            key = v.quant.lower()
            requirement = requirements_by_quant.get(key)
            local_blobs = kept_blobs.get(key, local_blobs_by_quant.get(key, {}))
            has_update = not is_partial and _variant_update_available_from_requirement(
                local_blobs, requirement, v.quant, alternates
            )
            downloaded = not is_partial and (
                key in kept_blobs
                or _is_fully_downloaded(v)
                or (has_update and _has_previous_download(v.quant, requirement))
            )
            engram_ready = _engram_ready(requirement, downloaded)
            # A quant whose table shard was skipped for a cached standalone table is on disk too.
            downloaded = downloaded or (bool(engram_ready) and not is_partial)
            if downloaded and hf_update_requirements is not None:
                has_update = has_update or _variant_update_available_from_requirement(
                    local_blobs,
                    hf_update_requirements.get(key),
                    v.quant,
                    alternates,
                    missing_is_update = False,
                )
            pending_drafter = _pending_drafter(requirement, v.quant)
            linked = (
                sum(shared_files.get(file.path, 0) for file in requirement.expected_files)
                if shared_files and requirement is not None and not downloaded
                else 0
            )
            if not downloaded:
                linked += _table_bytes_here(requirement)
            return GgufVariantDetail(
                filename = v.filename,
                quant = v.quant,
                display_label = v.display_label,
                size_bytes = v.size_bytes,
                download_size_bytes = (
                    requirement.download_size_bytes if requirement is not None else v.size_bytes
                ),
                pending_drafter_filename = (
                    pending_drafter.path if pending_drafter is not None else None
                ),
                pending_drafter_size_bytes = (
                    max(0, int(pending_drafter.size or 0)) if pending_drafter is not None else 0
                ),
                # Scan only partial variants, since it walks blobs/.
                download_remaining_bytes = (
                    variant_remaining_bytes(repo_id, requirement, repo_cache_dir)
                    if is_partial
                    else max(1, requirement.download_size_bytes - linked)
                    if linked
                    else None
                ),
                downloaded = downloaded,
                update_available = downloaded and has_update,
                partial = is_partial,
                partial_transport = (partial_quant_transports.get(v.quant) if is_partial else None),
                partial_resumable = (
                    is_partial and _partial_resumable_for_variant(repo_id, v.quant, repo_cache_dir)
                ),
                dependency_key = _variant_dependency_key(repo_id, v.filename),
                engram_precision = (
                    requirement.engram_precision if requirement is not None else None
                ),
                engram_ready = engram_ready,
            )

        engram_files = next(
            (r.engram_tables for r in requirements_by_quant.values() if r and r.engram_tables),
            (),
        )
        repo_tables = engram_tables((f.path, int(f.size or 0)) for f in engram_files)

        def _drafter_kinds() -> Optional[list[str]]:
            if siblings is None:
                return None
            published = [name for s in siblings if (name := getattr(s, "rfilename", None))]
            found: set[str] = set()
            for names in (published, *(list(by_filename) for by_filename, _ in cached_snapshots)):
                found.update(separate_drafter_kinds(names, repo_id))
            return sorted(found)

        if repo_tables and siblings is not None and _is_valid_repo_id(repo_id):
            remember_listing(
                repo_id,
                repo_tables,
                {q: r.engram_precision for q, r in requirements_by_quant.items() if r},
            )
        return GgufVariantsResponse(
            repo_id = repo_id,
            variants = [_variant_detail(v) for v in variants],
            has_vision = has_vision,
            default_variant = default_variant,
            dependencies_resolved = siblings is not None,
            drafter_kinds = _drafter_kinds(),
            engram_tables = [
                EngramTableDetail(
                    precision = table.precision,
                    filename = table.filename,
                    size_bytes = table.size_bytes,
                    downloaded = _table_cached(table.filename, table.size_bytes),
                    deletable = cache_reads_authorized
                    and standalone_table_cached(repo_id, table.precision),
                )
                for table in repo_tables
            ],
        )

    def _compute_with_cleanables() -> VariantsAnswer:
        # Returned with the answer: coalesced callers must all see the copy it answered from.
        response = _compute_with_folder()
        if cache_authorized[0]:
            response = _with_remembered_engram(
                repo_id, response, pinned_snapshot_for_request(repo_id, local_path)
            )
        answer = VariantsAnswer(
            response,
            answered_from[0],
            cache_authorized[0],
            variant_context_sources,
            _says_audio_cpp(hub_model_info[-1]) if hub_model_info else False,
        )
        for variant in response.variants:
            if Path(variant.filename).name.lower() not in _STRATA_PLE_FILENAMES:
                continue
            if not download_manifest.expected_path_is_safe(variant.filename):
                continue
            if variant.downloaded and answer.cache_authorized:
                path = _local_variant_gguf(answer, repo_id, variant, local_path)
                variant.is_strata_ple = bool(path and _has_strata_ple_header(Path(path)))
            elif not variant.downloaded:
                # Before download only the publisher's own root-level table names are known.
                variant.is_strata_ple = (
                    repo_id.lower() == "strata-engine/qwen4-35b-a3b-strata"
                    and variant.filename.lower() in _STRATA_PLE_FILENAMES
                )
        return answer

    def _compute_response(*, repo_only: bool = False) -> GgufVariantsResponse:
        skip = is_local_path(repo_id) or not _is_valid_repo_id(repo_id)
        # Apply the listing's authorization, or a 200 with an empty folder reveals a cached private repo.
        if not skip and hub_cached_read_refused(
            hf_token, repo_id = repo_id, is_cached = lambda: True, offline = bool(offline)
        ):
            skip = True
            # The route's context-length fallback walks these same caches.
            cache_authorized[0] = False
        scoped_responses = {}

        def _scoped_variant_row(snapshot: Path, quant: str):
            cached = scoped_responses.get(snapshot)
            if cached is None:
                original_source = answered_from[0]
                original_local = answered_locally[0]
                original_proven = locally_proven[0]
                try:
                    scoped = _compute(str(snapshot), repo_only = repo_only)
                finally:
                    locally_proven[0] = original_proven
                    answered_from[0] = original_source
                    # Restored: leaving it set would suppress the merge that reads it.
                    answered_locally[0] = original_local
                cached = {item.quant.lower(): item for item in scoped.variants}
                scoped_responses[snapshot] = cached
            return cached.get(quant.lower()) if quant else None

        def _scoped_quant_ready(snapshot: Path, quant: str) -> Optional[bool]:
            """Returns None for local-only requests, as companion readiness needs Hub metadata."""
            if prefer_local_cache or offline:
                return None
            row = _scoped_variant_row(snapshot, quant)
            return None if row is None else bool(row.downloaded)

        sources = {}
        if (
            include_cache_locations
            and not skip
            # hub_cached_read_refused already gates this; re-testing dropped authorized anonymous reads.
            and (not local_path or local_path == repo_id)
        ):
            from hub.utils.gguf_sources import (
                cached_gguf_source_partial,
                cached_gguf_sources,
            )
            sources = cached_gguf_sources(repo_id, scoped_ready = _scoped_quant_ready)
        try:
            response = _compute(repo_only = repo_only)
        except Exception as exc:
            if sources and (prefer_local_cache or offline or hf_error_status(exc) is None):
                response = GgufVariantsResponse(repo_id = repo_id, variants = [])
            else:
                if skip:
                    raise
                enriched = _mark_empty_dir_cleanables(
                    repo_id,
                    GgufVariantsResponse(repo_id = repo_id, variants = []),
                    _repo_cache_dir_for_request(repo_id, local_path),
                )
                if enriched.variants:
                    return enriched
                raise
        if sources and not answered_locally[0]:
            variants = {v.quant.lower(): v for v in response.variants}
            online_answer = not (prefer_local_cache or offline or answered_from[0])
            for key, source in sources.items():
                v = source.variant
                previous = variants.get(key)
                active_repo_dir = _repo_cache_dir_for_request(repo_id, None)
                if previous is not None and source.cache_path == str(active_repo_dir):
                    if previous.downloaded:
                        previous.cache_path = source.cache_path
                        variant_context_sources[key] = str(source.snapshot / v.filename)
                    continue
                variant_context_sources[key] = str(source.snapshot / v.filename)
                detail = GgufVariantDetail(
                    filename = v.filename,
                    quant = v.quant,
                    display_label = v.display_label,
                    size_bytes = v.size_bytes,
                    download_size_bytes = v.size_bytes,
                    # A source its snapshot lists as incomplete is a resumable row, not a copy to load.
                    downloaded = not source.incomplete,
                    partial = source.incomplete,
                    cache_path = source.cache_path,
                    dependency_key = _variant_dependency_key(repo_id, v.filename),
                )
                if source.incomplete:
                    variant_context_sources.pop(key, None)
                if online_answer:
                    checked = _scoped_variant_row(source.snapshot, key)
                    if checked is not None:
                        detail = checked.model_copy(update = {"cache_path": source.cache_path})
                        if detail.downloaded:
                            detail.filename = v.filename
                            detail.size_bytes = v.size_bytes
                        else:
                            variant_context_sources.pop(key, None)
                    elif cached_gguf_source_partial(repo_id, v.quant, source.snapshot):
                        # The current revision lacks this quant; only the copy's manifest and marker can judge it.
                        variant_context_sources.pop(key, None)
                        detail.downloaded = False
                        detail.partial = True
                elif cached_gguf_source_partial(repo_id, v.quant, source.snapshot):
                    # An incomplete remembered copy must not be offered to load.
                    variant_context_sources.pop(key, None)
                    detail.downloaded = False
                    detail.partial = True
                if detail.partial:
                    # Downloads land in the ACTIVE cache, so resume metadata comes from the active copy only.
                    resume_cache_dir = (
                        Path(source.cache_path)
                        if source.cache_path == str(active_repo_dir)
                        else active_repo_dir
                    )
                    detail = detail.model_copy(
                        update = {
                            "download_remaining_bytes": variant_remaining_bytes_from_state(
                                repo_id, v.quant, resume_cache_dir
                            ),
                            "partial_transport": _partial_transport_for_variant(
                                repo_id, v.quant, resume_cache_dir
                            ),
                            "partial_resumable": _partial_resumable_for_variant(
                                repo_id, v.quant, resume_cache_dir
                            ),
                        }
                    )
                variants[key] = detail
            response.variants = list(variants.values())
            response.has_vision = response.has_vision or any(s.has_vision for s in sources.values())
            if sources or not response.default_variant:
                ready = [v for v in response.variants if v.downloaded and not v.partial]
                response.default_variant = _default_variant_key(ready or response.variants, repo_id)
        if response.dependencies_resolved and locally_proven[0] is not None:
            rows = frozenset(
                (v.quant.lower(), v.filename)
                for v in response.variants
                if v.downloaded and v.quant and v.filename
            )
            if rows != locally_proven[0] or any(
                v.partial for v in response.variants if v.downloaded
            ):
                response = response.model_copy(update = {"dependencies_resolved": False})
        if skip or answered_locally[0]:
            return response
        return _mark_empty_dir_cleanables(
            repo_id, response, _repo_cache_dir_for_request(repo_id, local_path)
        )

    def _compute_with_folder() -> GgufVariantsResponse:
        from utils.models.model_config import is_hf_gguf_folder

        if not is_hf_gguf_folder(repo_id):
            return _compute_response()
        if local_path and local_path != repo_id:
            return _compute_response(repo_only = bool(cached_repo_ref_for_path(local_path)))
        folder = _compute_response()
        if not answered_locally[0]:
            return folder
        contexts = dict(variant_context_sources)
        answered_locally[0], answered_from[0] = False, None
        try:
            repo = _compute_response(repo_only = True)
        except Exception:
            repo = GgufVariantsResponse(repo_id = repo_id, variants = [])
        rows = {v.quant.lower(): v for v in repo.variants}
        held = {v.quant.lower(): v for v in folder.variants if v.downloaded}
        if rows.keys() <= held.keys():
            answered_locally[0], answered_from[0] = True, repo_id
            variant_context_sources.clear()
            variant_context_sources.update(contexts)
            return folder
        for key, v in held.items():
            variant_context_sources[key] = str(Path(repo_id).absolute() / v.filename)
        rows.update(held)
        variants = list(rows.values())
        ready = [v for v in variants if v.downloaded and not v.partial]
        return repo.model_copy(
            update = {
                "variants": variants,
                "has_vision": repo.has_vision or folder.has_vision,
                "default_variant": _default_variant_key(ready or variants, repo_id),
            }
        )

    from utils.hf_cache_settings import configured_cache_key

    inflight_key = (
        repo_id,
        account_access.managed_account(),
        bool(prefer_local_cache),
        bool(offline),
        bool(include_cache_locations),
        local_path or "",
        hf_cache_scan.token_fingerprint(hf_token),
        # A cache storage switch must not join a scan stuck on the old volume.
        configured_cache_key(),
    )
    try:
        answer = await _shared_variants_scan(
            inflight_key, in_scan_memo(_compute_with_cleanables), offline = bool(offline)
        )
        # Only after an empty GGUF listing, so GGUF answers never change.
        if not answer.response.variants and not local_path:
            mlx_answer = await _mlx_precision_variants_answer(
                repo_id,
                hf_token,
                offline,
                cache_readable = answer.cache_authorized,
                info = hub_model_info[-1] if hub_model_info and not offline else None,
                check_updates = not prefer_local_cache,
            )
            if mlx_answer is not None:
                return mlx_answer

        async def _extras() -> VariantsAnswer:
            local_only = offline or prefer_local_cache
            priced = await _with_lookup_tables(
                answer if local_only else await _with_snapshot_engram(answer, repo_id, hf_token),
                repo_id,
                hf_token = hf_token,
                offline = bool(offline),
                prefer_local_cache = bool(prefer_local_cache),
                local_path = local_path,
                listing_info = hub_model_info[-1] if hub_model_info else None,
            )
            priced = await _with_single_file_engram(
                priced,
                repo_id,
                hf_token = hf_token,
                offline = bool(offline),
                prefer_local_cache = bool(prefer_local_cache),
                local_path = local_path,
            )
            return await _with_engram_support(priced)

        return await _extras_or_list(inflight_key, answer, _extras)
    except HTTPException as exc:
        # Offline, a repo with no cached GGUF raises here, before the MLX fallback above.
        if (
            offline
            and exc.status_code == 404
            and not local_path
            and not hub_cached_read_refused(
                hf_token, repo_id = repo_id, is_cached = lambda: True, offline = True
            )
        ):
            mlx_answer = await _mlx_precision_variants_answer(repo_id, hf_token, True)
            if mlx_answer is not None:
                return mlx_answer
        raise
    except Exception as e:
        scrubbed = modelscope_missing(e) or download_registry.scrub_secrets(
            str(e), hf_token = hf_token
        )
        # Client-side HF errors (missing, gated, bad token) pass their status through.
        status = hf_error_status(e)
        if status is not None:
            raise HTTPException(status_code = status, detail = scrubbed)
        logger.error("Error listing GGUF variants for %s: %s", repo_id, scrubbed)
        raise HTTPException(
            status_code = 500,
            detail = "Failed to list GGUF variants: " + scrubbed,
        )


async def get_gguf_variants_response(
    repo_id: str,
    prefer_local_cache: bool = False,
    offline: bool = False,
    local_path: Optional[str] = None,
    hf_token: Optional[str] = None,
    include_cache_locations: bool = False,
) -> GgufVariantsResponse:
    answer = await get_gguf_variants_answer(
        repo_id,
        prefer_local_cache = prefer_local_cache,
        offline = offline,
        local_path = local_path,
        hf_token = hf_token,
        include_cache_locations = include_cache_locations,
    )
    return answer.response


async def cached_gguf_variant_source_path(
    repo_id: str,
    variant: str,
    hf_token: Optional[str] = None,
) -> Optional[str]:
    answer = await get_gguf_variants_answer(
        repo_id,
        hf_token = hf_token,
        include_cache_locations = True,
    )
    return (answer.variant_context_sources or {}).get((variant or "").strip().lower())
