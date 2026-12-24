# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Download orchestration."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Optional, Sequence, TYPE_CHECKING

from fastapi import HTTPException
from loggers import get_logger

from hub.schemas.downloads import (
    ActiveDownloadsResponse,
    CancelDownloadRequest,
    DownloadJobStatus,
    DownloadModelRequest,
)
from hub.utils import download_registry
from hub.utils import download_manifest
from hub.utils import gguf_plan
from hub.utils import inventory_scan as hf_cache_scan
from hub.utils.hf_cache_state import (
    has_active_incomplete_blobs,
    iter_repo_cache_dirs,
    preferred_repo_cache_dirs,
    repo_cache_dir_name,
    scoped_delete_root,
)
from hub.utils.snapshot_filters import blob_hashes_for_siblings
from hub.utils.paths import (
    is_valid_gguf_variant as _is_valid_gguf_variant,
    is_valid_repo_id as _is_valid_repo_id,
    resolve_cached_repo_id_case,
)
from hub.services import snapshot_progress
from hub.services import download_lifecycle
from hub.services import load_downloads
from hub.services.models import account_access, cache_inventory, gguf_variants

logger = get_logger(__name__)

if TYPE_CHECKING:
    import subprocess

_registry = download_registry.get_models_registry()


def _download_job_key(repo_id: str, variant: Optional[str]) -> str:
    return download_registry.normalize_job_key(
        f"{download_registry.normalize_repo_key(repo_id)}::{variant or ''}"
    )


# A scope rides the variant slot as "@name"; no GGUF quant label starts with "@", so a scoped job never collides with a real variant or the full snapshot.
_SCOPE_PREFIX = "@"


def _scope_variant(scope_id: Optional[str]) -> Optional[str]:
    scope = (scope_id or "").strip()
    return f"{_SCOPE_PREFIX}{scope}" if scope else None


def scoped_file_blob_hashes(
    repo_id: str,
    files: Sequence[str],
    hf_token: Optional[str],
    *,
    siblings: Optional[Sequence] = None,
) -> frozenset[str]:
    """Blob hashes for exactly ``files``, so a scoped job's progress, purge and peer protection cover its own files and nothing else in the repo."""
    wanted = set(files)
    if siblings is None:
        from huggingface_hub import HfApi
        siblings = HfApi().model_info(repo_id, files_metadata = True, token = hf_token).siblings
    return blob_hashes_for_siblings(
        [s for s in siblings if getattr(s, "rfilename", None) in wanted]
    )


def _job_status(
    key: str,
    *,
    repo_id: Optional[str] = None,
    variant: Optional[str] = None,
) -> DownloadJobStatus:
    state, error, generation = download_lifecycle.idle_status(
        _registry,
        key,
        repo_type = "model",
        repo_id = repo_id,
        variant = variant,
    )
    return DownloadJobStatus(
        state = state,
        error = error,
        generation = generation,
        attempt = _registry.current_attempt(key),
    )


def _diffusion_load_in_flight(repo_id: str) -> bool:
    """Whether the Images or Video backend is currently STAGING *repo_id* (or its companion base repo) for a load. Both stage through the same HF cache as the download worker, so starting a download now would put two writers on the same blobs, the race the llama.cpp guard below prevents for chat. Best-effort: an unavailable backend reports not-in-flight, so a probe failure never blocks a legitimate download."""
    key = download_registry.normalize_repo_key(repo_id)
    getters = []
    try:
        from core.inference.diffusion_engine_router import get_active_diffusion_engine
        getters.append(get_active_diffusion_engine)
    except Exception:
        pass
    try:
        from core.inference.video import get_video_backend
        getters.append(get_video_backend)
    except Exception:
        pass
    for get_backend in getters:
        try:
            backend = get_backend()
            for lid in getattr(backend, "loading_repo_ids", tuple)():
                if download_registry.normalize_repo_key(str(lid)) == key:
                    return True
        except Exception as e:
            logger.debug(f"Load-in-flight probe failed for {repo_id}: {e}")
            continue
    return False


def _load_in_flight(repo_id: str) -> bool:
    """Whether ANY loader is already fetching *repo_id*. Chat is not the only loader that downloads on the load path: the Images and Video backends stage their snapshots the same way, so both are consulted."""
    try:
        from core.inference.llama_cpp import hf_gguf_load_in_flight
        if hf_gguf_load_in_flight(repo_id):
            return True
    except Exception:
        pass
    try:
        from core.systemone.laya_runtime import loading_repo_ids
        key = download_registry.normalize_repo_key(repo_id)
        if any(download_registry.normalize_repo_key(r) == key for r in loading_repo_ids()):
            return True
    except Exception:
        pass
    return _diffusion_load_in_flight(repo_id)


def _load_in_flight_error(repo_id: str) -> HTTPException:
    return HTTPException(
        status_code = 409,
        detail = (
            f"A model load for '{repo_id}' is in progress and may be "
            "downloading it. Wait for the load to finish (or cancel it), "
            "then start the download."
        ),
    )


def _reject_if_load_in_flight(repo_id: str) -> None:
    if _load_in_flight(repo_id):
        raise _load_in_flight_error(repo_id)


def _reject_if_load_owned(key: str) -> None:
    if load_downloads.is_load_owned(_registry, key):
        raise HTTPException(
            status_code = 409,
            detail = (
                "A model load is fetching this repo. Wait for the load to finish "
                "(or cancel it), then start the download."
            ),
        )


def _spawn_download_worker(
    repo_id: str,
    variant: Optional[str],
    hf_token: Optional[str],
    use_xet: bool = True,
    protected_blob_hashes: Optional[frozenset[str]] = None,
    cache_env: Optional[dict[str, str]] = None,
    files: Optional[Sequence[str]] = None,
    allow_ambient_token: bool = True,
    engram_precision: Optional[str] = None,
) -> subprocess.Popen:
    args = ["--repo-id", repo_id]
    if variant:
        args.extend(["--variant", variant])
    if variant and engram_precision:
        args.extend(["--engram", engram_precision])
    return download_lifecycle.spawn_worker(
        args,
        hf_token,
        use_xet = use_xet,
        protected_blob_hashes = protected_blob_hashes,
        cache_env = cache_env,
        allow_ambient_token = allow_ambient_token,
        files = files,
    )


def _download_cache_paths(download_dir: Optional[str]):
    """The Models folder, or the chosen Download to folder registered as a known cache and a Custom Folder."""
    from utils.hf_cache_settings import (
        download_cache_paths,
        get_hf_cache_paths,
        remember_cache_home,
    )

    if not (download_dir or "").strip():
        return get_hf_cache_paths()
    if account_access.managed_account():
        raise HTTPException(status_code = 403, detail = "Only the owner can choose a download folder.")
    try:
        paths = download_cache_paths(download_dir)
    except ValueError as e:
        raise HTTPException(status_code = 400, detail = str(e)) from e
    if paths.cache_home == get_hf_cache_paths().cache_home:
        return paths
    remember_cache_home(paths.cache_home)
    from hub.services.models.local_inventory import add_scan_folder_response

    try:
        add_scan_folder_response(str(paths.cache_home))
    except HTTPException as e:
        # Still listed through the known caches; Custom Folders only makes it visible there.
        logger.warning("Download folder not added to Custom Folders: %s", e.detail)
    return paths


def _gguf_update_cache_paths(repo_id: str, variant: Optional[str], cache_path: str):
    from hub.utils.host_paths import resolve_host_path_reference
    from utils.hf_cache_settings import get_hf_cache_paths, paths_for_known_hub_cache

    if (variant and not _is_valid_gguf_variant(variant)) or not _is_valid_repo_id(repo_id):
        raise HTTPException(status_code = 400, detail = "An update needs a valid repo and variant.")
    path = resolve_host_path_reference(cache_path) or cache_path
    root = scoped_delete_root("model", repo_id, path)
    if root is None or not Path(path).expanduser().exists():
        raise HTTPException(
            status_code = 400, detail = "The selected copy is no longer in a known cache."
        )
    active = get_hf_cache_paths()
    # Managed accounts can only write to the Models folder.
    redirected = account_access.managed_account() and root != active.hub_cache.resolve()
    target = active.hub_cache.resolve() if redirected else root
    # A whole-snapshot job skips every GGUF and would move refs/main off the quants it writes beside.
    if not variant and any(
        any(p.suffix.lower() == ".gguf" for p in (copy / "snapshots").glob("*/**/*"))
        for copy in iter_repo_cache_dirs("model", repo_id)
        if copy.parent.resolve() == target
    ):
        raise HTTPException(
            status_code = 400,
            detail = "The copy this update writes into holds GGUF quants; update them one variant at a time.",
        )
    if redirected:
        return active, None
    expected = repo_cache_dir_name("model", repo_id).lower()
    resolved = Path(path).expanduser().resolve(strict = False)
    repo_dir = next(p for p in (resolved, *resolved.parents) if p.name.lower() == expected)
    return paths_for_known_hub_cache(root), repo_dir.name.split("--", 1)[1].replace("--", "/")


def _gate_hub_cache(download_dir: Optional[str]) -> Optional[Path]:
    """The Hub cache a job with ``download_dir`` writes into, without registering the folder; None
    (the Models folder) for no folder or one the job itself will refuse."""
    # Resolving creates the folder, and a managed account's folder is refused later anyway.
    if not (download_dir or "").strip() or account_access.managed_account():
        return None
    try:
        from utils.hf_cache_settings import download_cache_paths
        return Path(download_cache_paths(download_dir).hub_cache)
    except Exception:  # noqa: BLE001 - an invalid folder is the job's to report
        return None


async def _audio_cpp_target(
    repo_id: str,
    variant: Optional[str],
    hf_token: Optional[str] = None,
    persist: bool = False,
    stale_gate: bool = True,
    hub_cache: Optional[Path] = None,
) -> tuple[str, Optional[str]]:
    """audio.cpp umbrella folder rows run on the umbrella repo under a path-qualified variant key."""
    text = (repo_id or "").strip()
    from core.inference.audio_cpp_server import AudioCppRuntimeTooOldError

    if not text.lower().startswith("audio-cpp/audio.cpp-gguf/"):
        # A variant-less job is a full snapshot, which never fetches a GGUF (SNAPSHOT_IGNORE_PATTERNS).
        if persist and stale_gate and variant:
            from core.inference.audio_cpp_models import refuse_stale_download
            try:
                await asyncio.to_thread(
                    refuse_stale_download, text, variant, hf_token, hub_cache = hub_cache
                )
            except AudioCppRuntimeTooOldError as exc:
                raise HTTPException(status_code = 409, detail = str(exc)) from exc
        return text, variant

    try:
        from core.inference.audio_cpp_models import download_target
        target = await asyncio.to_thread(
            download_target, text, (variant or "").strip() or None, hf_token, persist, hub_cache
        )
    except AudioCppRuntimeTooOldError as exc:
        raise HTTPException(status_code = 409, detail = str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 - an unresolvable row downloads nothing
        logger.warning("Could not resolve the audio model %s for download: %s", text, exc)
        target = None
    if target is None:
        raise HTTPException(status_code = 404, detail = f"No downloadable GGUF variant in {text}.")
    return target


async def _refuse_stale_scoped_download(
    repo_id: str,
    files: list[str],
    hf_token: Optional[str],
    hub_cache: Optional[Path] = None,
) -> None:
    """A scoped job skips ``_audio_cpp_target``; its audio GGUFs get the same old-runtime gate."""
    from core.inference.audio_cpp_models import refuse_stale_download
    from core.inference.audio_cpp_server import AudioCppRuntimeTooOldError

    try:
        await asyncio.to_thread(
            refuse_stale_download, repo_id, None, hf_token, files = files, hub_cache = hub_cache
        )
    except AudioCppRuntimeTooOldError as exc:
        raise HTTPException(status_code = 409, detail = str(exc)) from exc


async def download_model_response(
    body: DownloadModelRequest,
    hf_token: Optional[str] = None,
    *,
    allow_ambient_token: bool = True,
):
    """With allow_ambient_token=False, API-named repos stay anonymous unless the caller sent a token."""
    from core.training.account_jobs import account_is_retired

    if account_is_retired():
        raise HTTPException(status_code = 403, detail = "Account is retired")
    hf_token = account_access.account_hf_token(hf_token)
    allow_ambient_token = allow_ambient_token and not account_access.managed_account()
    # The old-runtime preflight resolves with ambient credentials (resolve() has no anonymous mode),
    # so a caller that must stay anonymous skips it for repos other than the public umbrella.
    stale_gate = bool(hf_token) or allow_ambient_token
    update_cache_path = getattr(body, "update_cache_path", None)
    cache_paths = None
    update_repo_id = None
    if update_cache_path is not None:
        if not update_cache_path.strip() or body.scope_id:
            raise HTTPException(status_code = 400, detail = "An update needs an installed copy.")
        cache_paths, update_repo_id = await asyncio.to_thread(
            _gguf_update_cache_paths, body.repo_id.strip(), body.gguf_variant, update_cache_path
        )
    gate_cache = (
        cache_paths.hub_cache
        if cache_paths is not None
        else _gate_hub_cache(getattr(body, "download_dir", None))
    )
    if body.gguf_variant or not body.scope_id:
        target_repo, target_variant = await _audio_cpp_target(
            body.repo_id,
            body.gguf_variant,
            hf_token,
            persist = True,
            stale_gate = stale_gate,
            hub_cache = gate_cache,
        )
        if target_repo != body.repo_id.strip():
            if update_cache_path is not None:
                cache_paths, update_repo_id = await asyncio.to_thread(
                    _gguf_update_cache_paths, target_repo, target_variant, update_cache_path
                )
            body = body.model_copy(update = {"repo_id": target_repo, "gguf_variant": target_variant})
    repo_id = body.repo_id.strip()
    if not _is_valid_repo_id(repo_id):
        raise HTTPException(
            status_code = 400,
            detail = f"Invalid repo_id: {repo_id!r}",
        )
    if account_access.managed_account():
        await asyncio.to_thread(account_access.authorize_download, repo_id, "model", hf_token)
    # Canonicalize so two different-cased paste-ins share one job + cache dir.
    repo_id = update_repo_id or await asyncio.to_thread(
        resolve_cached_repo_id_case, repo_id, repo_type = "model"
    )

    # Avoid concurrent writers to the same HF cache files.
    _reject_if_load_in_flight(repo_id)

    variant = (body.gguf_variant or "").strip() or None
    if variant is not None and not _is_valid_gguf_variant(variant):
        raise HTTPException(
            status_code = 400,
            detail = f"Invalid gguf_variant: {variant!r}",
        )
    # A scoped job fetches only `files` and keys itself apart from the repo's full snapshot.
    scoped_files = [f for f in (body.files or []) if f and f.strip()]
    engram_precision = (body.engram_precision or "").strip() or None
    if engram_precision and (variant is None or body.scope_id):
        raise HTTPException(
            status_code = 400,
            detail = "engram_precision needs a gguf_variant and no scope_id.",
        )
    scope_variant = _scope_variant(body.scope_id)
    if scope_variant is not None:
        if variant is not None:
            raise HTTPException(
                status_code = 400,
                detail = "scope_id and gguf_variant are mutually exclusive.",
            )
        if not scoped_files:
            raise HTTPException(status_code = 400, detail = "scope_id requires a non-empty files list.")
        if not _is_valid_gguf_variant(scope_variant):
            raise HTTPException(status_code = 400, detail = f"Invalid scope_id: {body.scope_id!r}")
        variant = scope_variant
        if stale_gate:
            await _refuse_stale_scoped_download(repo_id, scoped_files, hf_token, gate_cache)
    key = _download_job_key(repo_id, variant)
    _reject_if_load_owned(key)
    # Size and Auto resolution may perform network probes, so keep both off the event loop.
    sized_since = time.monotonic()
    largest_file_bytes = await asyncio.to_thread(
        download_lifecycle.largest_download_file_bytes,
        "model",
        repo_id,
        variant = variant,
        # Mirror the claim and the worker below: files are honoured only under a scope_id.
        files = scoped_files if scope_variant is not None else None,
        hf_token = hf_token,
        allow_ambient_token = allow_ambient_token,
        # The table this job fetches, which can be the largest file and decide the transport.
        engram_precision = engram_precision,
    )
    use_xet, transport_reason = await asyncio.to_thread(
        download_lifecycle.resolve_requested_use_xet,
        getattr(body, "transport_mode", None),
        body.use_xet,
        largest_file_bytes = largest_file_bytes,
    )
    transport = download_lifecycle.resolve_transport(use_xet, largest_file_bytes = largest_file_bytes)
    logger.info("Download transport for %s: %s (%s)", repo_id, transport, transport_reason)
    if cache_paths is None:
        cache_paths = await asyncio.to_thread(
            _download_cache_paths, getattr(body, "download_dir", None)
        )
    cache_env = cache_paths.child_env({})
    variant_blob_hashes = frozenset()
    variant_progress_blob_hashes = frozenset()
    completed_baseline_bytes = 0
    if variant is not None:
        try:
            if scope_variant is not None:
                # A scope owns exactly its own files: same set for purge and for progress.
                variant_blob_hashes = await asyncio.to_thread(
                    scoped_file_blob_hashes,
                    repo_id,
                    scoped_files,
                    hf_token,
                    siblings = download_lifecycle.repo_siblings_fetched_since(
                        "model",
                        repo_id,
                        hf_token,
                        allow_ambient_token = allow_ambient_token,
                        since = sized_since,
                    ),
                )
                variant_progress_blob_hashes = variant_blob_hashes
            elif engram_precision:
                # The worker fetches the swapped plan, so progress counts the table, not the shard.
                requirement = await asyncio.to_thread(
                    gguf_variants.gguf_variant_requirements, repo_id, variant, hf_token
                )
                if requirement is not None and requirement.engram_table(engram_precision) is None:
                    raise HTTPException(
                        status_code = 400,
                        detail = f"{repo_id} publishes no {engram_precision} Engram table.",
                    )
                if requirement is not None and (requirement.engram_precision or "").upper() == (
                    engram_precision.upper()
                ):
                    # The quant's own table: the same job as naming none, so it dedupes like one.
                    engram_precision = None
                elif requirement is not None:
                    swapped = requirement.with_engram(engram_precision)
                    variant_blob_hashes = swapped.main_hashes
                    variant_progress_blob_hashes = swapped.required_hashes
            if scope_variant is None and not engram_precision:
                repo_cache_dir = cache_paths.hub_cache / repo_cache_dir_name("model", repo_id)
                variant_blob_hashes = await asyncio.to_thread(
                    gguf_variants.gguf_variant_blob_hashes,
                    repo_id,
                    variant,
                    hf_token,
                    include_companions = False,
                    repo_cache_dir = repo_cache_dir,
                )
                variant_progress_blob_hashes = await asyncio.to_thread(
                    gguf_variants.gguf_variant_blob_hashes,
                    repo_id,
                    variant,
                    hf_token,
                    include_companions = True,
                    repo_cache_dir = repo_cache_dir,
                )
        except HTTPException:
            raise
        except Exception as e:
            logger.warning(
                "GGUF hash pre-resolution failed for %s [%s]; continuing without "
                "a completed-bytes baseline or peer-protection hashes (the worker "
                "re-resolves its own blobs before purging): %s",
                repo_id,
                variant,
                download_registry.scrub_secrets(str(e), hf_token = hf_token),
            )
        has_variant_resume_state = (
            download_manifest.has_cancel_marker(
                "model", repo_id, variant, hub_cache = cache_paths.hub_cache
            )
            or download_manifest.read_manifest(
                "model", repo_id, variant, hub_cache = cache_paths.hub_cache
            )
            is not None
        )
        if variant_progress_blob_hashes and not has_variant_resume_state:
            completed_baseline_bytes = await asyncio.to_thread(
                download_registry.completed_blob_bytes,
                "model",
                repo_id,
                variant_progress_blob_hashes,
                root = cache_paths.hub_cache,
            )

    def claim_and_launch():
        # Claim and launch as one op off the loop: a queued cancel must not orphan a claimed job.
        claimed, claim_state = _registry.claim(
            key,
            transport,
            repo_type = "model",
            repo_id = repo_id,
            variant = variant,
            blob_hashes = variant_blob_hashes,
            progress_blob_hashes = variant_progress_blob_hashes,
            completed_baseline_bytes = completed_baseline_bytes,
            admission_check = lambda: not _load_in_flight(repo_id),
            hub_cache = str(cache_paths.hub_cache),
            xet_cache = str(cache_paths.xet_cache),
            scoped_files = scoped_files if scope_variant is not None else None,
            engram_precision = engram_precision if variant and scope_variant is None else None,
        )
        generation = _registry.current_generation(key)
        if not claimed:
            download_lifecycle.require_download_account(_registry, key)
            if claim_state == "admission_blocked":
                raise _load_in_flight_error(repo_id)
            if claim_state == "engram_mismatch":
                raise HTTPException(
                    status_code = 409,
                    detail = (
                        f"A download of '{repo_id}' [{variant}] is already fetching a different "
                        "Engram table. Wait for it to finish (or cancel it), then start this one."
                    ),
                )
            if claim_state == "scope_file_mismatch":
                raise HTTPException(
                    status_code = 409,
                    detail = (
                        f"Another download for '{repo_id}' is already fetching a different "
                        "set of files. Wait for it to finish (or cancel it), then start "
                        "this one."
                    ),
                )
            # claim_state is the blocking job's state. Attaching and accepting are one verdict: only this key's own in-flight job can be joined, and a cross-variant conflict or in-progress delete joined nothing.
            _reject_if_load_owned(key)
            adoptable = _registry.adoptable(key)
            return {
                "job_key": key,
                "state": claim_state,
                "accepted": adoptable,
                "attached": adoptable,
                "generation": generation,
                # An adopted job keeps the transport it started on, so report it rather than let the caller assume the one it asked for.
                "transport": _registry.job_transport(key),
                # And its cancel marker: a run that fell back from Xet to HTTP still cancels into a restart-only partial.
                "cancel_transport": _registry.job_cancel_transport(key),
            }
        # Record ownership with the claim, not at launch, or the last downloader keeps the key.
        download_lifecycle.record_download_account(_registry, key)
        # Only then read the tombstone: an account retired during the awaits must not spawn.
        download_lifecycle.require_live_account(_registry, key)
        download_manifest.clear_cancel_marker(
            "model",
            repo_id,
            variant,
            hub_cache = cache_paths.hub_cache,
        )
        # Blobs a concurrent same-repo variant is already writing, such as a shared mmproj: the worker must not purge these during cache preparation.
        protected_blob_hashes = _registry.peer_blob_hashes(key) if variant else frozenset()

        label = f"{repo_id}{f' [{variant}]' if variant else ''}"
        state = download_lifecycle.launch_worker(
            _registry,
            key,
            spawn = lambda: _spawn_download_worker(
                repo_id,
                variant,
                hf_token,
                use_xet = use_xet,
                protected_blob_hashes = protected_blob_hashes,
                cache_env = cache_env,
                files = scoped_files if scope_variant is not None else None,
                allow_ambient_token = allow_ambient_token,
                engram_precision = engram_precision,
            ),
            hf_token = hf_token,
            allow_ambient_token = allow_ambient_token,
            label = label,
            log_prefix = "Download",
            logger = logger,
            repo_type = "model",
            repo_id = repo_id,
            transport = transport,
            watch_name = f"hf-download-watch-{repo_id}",
        )

        return {
            "job_key": key,
            "state": state,
            "accepted": True,
            "attached": False,
            "generation": generation,
            # The transport actually resolved: an explicit "xet" is downgraded to HTTP where hf_xet is unavailable, and a client that assumed its request stood would offer the wrong stop control.
            "transport": transport,
        }

    return await asyncio.to_thread(claim_and_launch)


def retire_account_downloads() -> None:
    """Cancel and reap this account's model downloads before its roots are renamed aside."""
    stragglers = []
    for job in _registry.active_job_refs():
        if not download_lifecycle.download_belongs_to_account(_registry, job.key):
            continue
        download_lifecycle.cancel_worker(
            _registry, job.key, generation = job.generation, label = "model", logger = logger
        )
        proc = _registry.get_process(job.key)
        if proc is None:
            continue
        try:
            proc.wait(timeout = 10)
        except Exception:
            stragglers.append(job.key)
    if stragglers:
        raise RuntimeError(
            f"Retired account model downloads have not stopped: {sorted(stragglers)}"
        )


async def cancel_download_model_response(body: CancelDownloadRequest):
    """Cancel an in-flight model download (SIGKILL; HF cache resumes on next download)."""
    target_repo, target_variant = await _audio_cpp_target(body.repo_id, body.gguf_variant)
    if target_repo != body.repo_id.strip():
        body = body.model_copy(update = {"repo_id": target_repo, "gguf_variant": target_variant})
    repo_id = body.repo_id.strip()
    if not _is_valid_repo_id(repo_id):
        raise HTTPException(
            status_code = 400,
            detail = f"Invalid repo_id: {repo_id!r}",
        )
    repo_id = await asyncio.to_thread(resolve_cached_repo_id_case, repo_id, repo_type = "model")
    variant = (body.gguf_variant or "").strip() or None
    if variant is not None and not _is_valid_gguf_variant(variant):
        raise HTTPException(
            status_code = 400,
            detail = f"Invalid gguf_variant: {variant!r}",
        )
    key = _download_job_key(repo_id, variant)
    from hub.services import training_downloads

    if training_downloads.is_training_variant(variant):
        state = await asyncio.to_thread(training_downloads.cancel, key, body.generation)
        return {"job_key": key, "state": state}
    if load_downloads.is_load_owned(_registry, key):
        raise HTTPException(
            status_code = 409,
            detail = "This repo is being fetched by a model load; cancel the load instead.",
        )

    state = download_lifecycle.cancel_worker(
        _registry,
        key,
        generation = body.generation,
        label = repo_id,
        logger = logger,
    )
    return {"job_key": key, "state": state}


async def get_download_status_response(repo_id: str, gguf_variant: str = "") -> DownloadJobStatus:
    """Return the latest state of a background download job."""
    requested = (repo_id or "").strip(), (gguf_variant or "").strip() or None
    try:
        repo_id, gguf_variant = await _audio_cpp_target(repo_id, gguf_variant)
    except HTTPException:
        return DownloadJobStatus(state = "idle")
    repo_id = repo_id.strip()
    if not _is_valid_repo_id(repo_id):
        return DownloadJobStatus(state = "idle")
    repo_id = await asyncio.to_thread(resolve_cached_repo_id_case, repo_id, repo_type = "model")
    variant = (gguf_variant or "").strip() or None
    key = _download_job_key(repo_id, variant)
    status = _job_status(key, repo_id = repo_id, variant = variant)
    if requested[0] != repo_id:
        # An umbrella folder row: echo the names the caller asked about, not the umbrella job's.
        update = {
            name: value
            for name, value in (("repo_id", requested[0]), ("variant", requested[1]))
            if name in type(status).model_fields
        }
        status = status.model_copy(update = update) if update else status
    return status


async def get_active_downloads_response(repo_id: str = "") -> ActiveDownloadsResponse:
    """Umbrella jobs report under their row id and variant; a row id filters to that row's jobs."""
    from core.inference.audio_cpp_models import folder_row_for_download, repo_of

    repo_id = repo_id.strip()
    row_filter = None
    if repo_id.lower().startswith("audio-cpp/audio.cpp-gguf/"):
        row_filter = repo_id.lower()
        repo_id = repo_of(repo_id) or repo_id
    if repo_id and not _is_valid_repo_id(repo_id):
        return ActiveDownloadsResponse(downloads = [])
    canonical_repo_id = (
        await asyncio.to_thread(resolve_cached_repo_id_case, repo_id, repo_type = "model")
        if repo_id
        else None
    )
    refs = download_lifecycle.active_download_refs(
        _registry,
        canonical_repo_id,
        with_variant = True,
    )

    def _as_rows():
        out = []
        for ref in refs:
            row = folder_row_for_download(ref.repo_id, ref.variant)
            if row is not None:
                ref = ref.model_copy(update = {"repo_id": row[0], "variant": row[1]})
            if row_filter is None or ref.repo_id.lower() == row_filter:
                out.append(ref)
        return out

    return ActiveDownloadsResponse(downloads = await asyncio.to_thread(_as_rows))


def _variant_transport_status(
    repo_id: str,
    variant: str,
    hf_token: Optional[str],
    *,
    hub_cache: Optional[Path] = None,
) -> dict:
    repo_cache_dir = hub_cache / repo_cache_dir_name("model", repo_id) if hub_cache else None
    incomplete_hashes = download_registry.incomplete_blob_hashes(
        "model",
        repo_id,
        active_only = True,
        root = hub_cache,
    )
    variant_hashes = gguf_variants.gguf_variant_blob_hashes(
        repo_id,
        variant,
        hf_token,
        allow_remote = False,
        repo_cache_dir = repo_cache_dir,
    )
    has_partial = hf_cache_scan.is_variant_partial(
        repo_id,
        variant,
        incomplete_blob_hashes = incomplete_hashes,
        variant_blob_hashes = variant_hashes,
        repo_cache_dir = repo_cache_dir,
    )
    last_transport = hf_cache_scan.partial_transport_for("model", repo_id, variant, repo_cache_dir)
    if (
        last_transport is None
        and has_partial
        and incomplete_hashes
        and variant_hashes
        and incomplete_hashes.intersection(variant_hashes)
    ):
        last_transport = download_registry.read_active_transport_marker(
            "model",
            repo_id,
            variant,
            root = hub_cache,
        )
    # A partial counts toward "resumable" only while a writer that reopens it is installed, since the next download start sweeps whatever cannot be reopened.
    resumable_hashes = download_registry.incomplete_blob_hashes(
        "model",
        repo_id,
        active_only = True,
        resumable_only = True,
        root = hub_cache,
    )
    has_resumable_incomplete = bool(
        resumable_hashes and variant_hashes and resumable_hashes.intersection(variant_hashes)
    )
    return {
        "has_partial": has_partial,
        "last_transport": last_transport,
        "resumable": (
            has_resumable_incomplete and last_transport == download_registry.TRANSPORT_HTTP
        ),
    }


async def get_model_transport_status_response(
    repo_id: str,
    gguf_variant: str = "",
    hf_token: Optional[str] = None,
    *,
    update_cache_path: Optional[str] = None,
) -> dict:
    """Resumable only for HTTP partials; XET partials report has_partial, but hf_xet restarts them."""
    hub_cache = None
    if update_cache_path:
        paths, update_repo_id = await asyncio.to_thread(
            _gguf_update_cache_paths, repo_id.strip(), gguf_variant, update_cache_path
        )
        hub_cache = paths.hub_cache
        repo_id = update_repo_id or repo_id.strip()
    else:
        try:
            repo_id, gguf_variant = await _audio_cpp_target(repo_id, gguf_variant, hf_token)
        except HTTPException:
            pass
    if account_access.managed_account():
        await asyncio.to_thread(account_access.require_download_progress_access, _registry, repo_id)
        hf_token = account_access.account_hf_token(hf_token)
    repo_id = repo_id.strip()
    if not _is_valid_repo_id(repo_id):
        return {"has_partial": False, "last_transport": None, "resumable": False}
    variant = (gguf_variant or "").strip()
    if variant:
        if not _is_valid_gguf_variant(variant):
            return {"has_partial": False, "last_transport": None, "resumable": False}
        return await asyncio.to_thread(
            _variant_transport_status, repo_id, variant, hf_token, hub_cache = hub_cache
        )
    return {
        "has_partial": has_active_incomplete_blobs("model", repo_id, root = hub_cache),
        "last_transport": download_registry.read_active_transport_marker(
            "model", repo_id, root = hub_cache
        ),
        "resumable": download_registry.is_resumable_partial("model", repo_id, root = hub_cache),
    }


def _variant_manifest_in_any_cache(
    repo_id: str,
    variant: str,
    *,
    force_active: bool = False,
    active_root: Optional[Path] = None,
) -> Optional[download_manifest.Manifest]:
    """The manifest half of :func:`_variant_manifest_decision`."""
    return _variant_manifest_decision(
        repo_id, variant, force_active = force_active, active_root = active_root
    )[1]


def _variant_manifest_decision(
    repo_id: str,
    variant: str,
    *,
    force_active: bool = False,
    active_root: Optional[Path] = None,
) -> "tuple[str, Optional[download_manifest.Manifest]]":
    """Found, absent or refused; refusals are not re-read by another route. Every candidate must agree."""
    found: list[download_manifest.Manifest] = []
    # active_root is the root the job records, which is the one snapshot_progress scans and not necessarily the configured default.
    active_manifest = download_manifest.read_manifest(
        "model", repo_id, variant, hub_cache = active_root
    )
    if active_manifest is not None:
        found.append(active_manifest)
    # The active cache was just probed above and a state-dir miss is not free, so skip the entry that repeats it; usually preferred_repo_cache_dirs returns only that entry.
    active = download_manifest._canonical_hub_cache(active_root)
    # The SAME cache dirs snapshot_progress will scan: a remembered cache's manifest for the same variant would have its hashes applied to the active root's blobs, leaving the card at 0 B.
    for entry in preferred_repo_cache_dirs(
        "model", repo_id, force_active = force_active, active_root = active_root
    ):
        if active is not None and download_manifest._canonical_hub_cache(entry.parent) == active:
            if active_manifest is None:
                # Anything returned for a cache with no manifest of its own would be another cache's answer applied to its blobs.
                return ("refused", None)
            continue
        manifest = download_manifest.read_manifest(
            "model",
            repo_id,
            variant,
            hub_cache = entry.parent,
        )
        if manifest is None:
            # A scanned cache that contributed NOTHING may hold the complete snapshot, since a manifest can be deleted or never written, and another cache's hashes would filter out every blob AND disable the name-based fallback.
            return ("refused", None)
        found.append(manifest)
    if not found:
        return ("absent", None)
    # Disagreeing manifests are refused: one cache's hashes would filter out another's blobs.
    # None degrades to the name-based fallback.
    first = _manifest_hashes(found[0])
    if any(_manifest_hashes(m) != first for m in found[1:]):
        return ("refused", None)
    return ("found", found[0])


def _manifest_hashes(manifest: download_manifest.Manifest) -> frozenset[str]:
    """The manifest's expected-file identity, for comparing two caches' answers."""
    return frozenset(f"{f.sha256 or ''}:{f.path}:{f.size}" for f in (manifest.expected_files or ()))


async def get_gguf_download_progress_response(
    repo_id: str,
    variant: str = "",
    expected_bytes: int = 0,
    hf_token: Optional[str] = None,
    engram_precision: str = "",
) -> dict:
    """Return download progress for a specific GGUF variant; ``engram_precision`` measures a load
    that fetches that standalone Engram table in place of the quant's own table shard."""
    from hub.services import training_downloads

    if training_downloads.is_training_variant(variant):
        key = _download_job_key(repo_id, variant)
        return await asyncio.to_thread(training_downloads.progress, key)
    try:
        repo_id, variant = await _audio_cpp_target(repo_id, variant, hf_token)
    except HTTPException:
        pass
    variant = variant or ""
    if account_access.managed_account():
        await asyncio.to_thread(account_access.require_download_progress_access, _registry, repo_id)
        hf_token = account_access.account_hf_token(hf_token)
    expected_total = max(expected_bytes, 0)
    progress_variant = variant.strip() or None
    if progress_variant is not None and not _is_valid_gguf_variant(progress_variant):
        return {
            "downloaded_bytes": 0,
            "completed_bytes": 0,
            "complete_on_disk": False,
            "expected_bytes": expected_total,
            "progress": 0,
            "cache_path": None,
        }

    plan_files: list[tuple[bool, frozenset[str]]] = []

    def _progress_plan(resolved_repo_id: str, token: Optional[str]):
        requirement = gguf_variants.gguf_variant_requirements(
            resolved_repo_id,
            progress_variant,
            token,
        )
        if requirement is None:
            return None
        plan = (
            _engram_progress_plan(
                resolved_repo_id,
                requirement,
                engram_precision,
                # A live download job fetches the standalone table even when a shard holds it.
                table_shard_ok = not _download_worker_live(
                    _download_job_key(resolved_repo_id, progress_variant)
                ),
            )
            if engram_precision
            else requirement
        )
        if plan is not requirement:
            plan_files[:] = [(False, frozenset(f.path for f in plan.expected_files))]
        elif getattr(plan, "engram_tables", ()):
            plan_files[:] = [(True, _engram_table_paths(plan.expected_files))]
        return plan

    def _manifest_accepts(manifest: download_manifest.Manifest) -> bool:
        # A manifest for another Engram table never verifies: without this check, progress stuck at 99%.
        if not plan_files:
            return True
        tables_only, wanted = plan_files[0]
        files = manifest.expected_files or ()
        return wanted == (
            _engram_table_paths(files) if tables_only else frozenset(f.path for f in files)
        )

    def _metadata_resolver(
        resolved_repo_id: str, token: Optional[str]
    ) -> tuple[int, frozenset[str]]:
        if progress_variant is None:
            return expected_total, frozenset()
        requirement = _progress_plan(resolved_repo_id, token)
        if requirement is not None:
            return requirement.download_size_bytes, requirement.required_hashes
        job_key = _download_job_key(resolved_repo_id, progress_variant)
        job = _registry.get_job(job_key)
        # getattr, the same way snapshot_progress reads it: a registry without the accessor simply has no recorded root.
        get_job_metadata = getattr(_registry, "get_job_metadata", None)
        job_metadata = get_job_metadata(job_key) if callable(get_job_metadata) else None
        hub_cache = getattr(job_metadata, "hub_cache", None)
        verdict, manifest = _variant_manifest_decision(
            resolved_repo_id,
            progress_variant,
            # Same scoping rule snapshot_progress applies to its own scan.
            force_active = job.state in {"running", "cancelling"},
            active_root = Path(hub_cache) if hub_cache else None,
        )
        if getattr(job_metadata, "scoped_files", ()) and (
            manifest is None
            or not snapshot_progress.manifest_matches_download(manifest, job_metadata)
        ):
            # Until this job's worker publishes a manifest, an older scope's must not supply bytes or completion.
            return (
                0,
                frozenset(getattr(job_metadata, "progress_blob_hashes", ()) or ()),
            )
        if manifest is not None:
            total = sum(max(0, int(file.size or 0)) for file in manifest.expected_files)
            if not progress_variant.startswith(_SCOPE_PREFIX):
                # Offline fallback: an older local revision's manifest must not shrink the caller's estimate.
                total = max(total, expected_total)
            return (
                total,
                frozenset(file.sha256 for file in manifest.expected_files if file.sha256),
            )
        if verdict == "refused":
            # A refusal is not a miss: the blob-hash helper reads the DEFAULT cache's manifest with none of this scoping, so falling through reinstates the hashes just rejected. An empty set degrades to the per-entry name-based fallback.
            return (expected_total, frozenset())
        return (
            expected_total,
            gguf_variants.gguf_variant_blob_hashes(
                resolved_repo_id,
                progress_variant,
                token,
                allow_remote = False,
                repo_cache_dir = (
                    Path(hub_cache) / repo_cache_dir_name("model", resolved_repo_id)
                    if hub_cache
                    else None
                ),
            ),
        )

    def _expected_files_resolver(
        resolved_repo_id: str, token: Optional[str]
    ) -> Sequence[download_manifest.ExpectedFile]:
        """What HF says this variant should contain, paths and declared sizes. The only thing that lets a finished variant whose manifest is missing settle terminal instead of staying partial forever, so it has to be the metadata's own file list: a byte tally from the shared blobs/ dir cannot tell this quant's bytes from a sibling's. The requirement lookup is cached, and snapshot_progress calls this only once a reading has otherwise passed for complete."""
        if progress_variant is None:
            return ()
        requirement = _progress_plan(resolved_repo_id, token)
        return requirement.expected_files if requirement is not None else ()

    def _variant_file_matcher(path: str, *, companions: bool = True) -> bool:
        # mmproj and MTP drafter belong to every variant; companions=False asks whether the quant
        # ITSELF is present.
        if progress_variant is None:
            return False
        if gguf_plan.is_main_gguf_variant_path(path, progress_variant):
            return True
        return companions and gguf_plan.is_companion_gguf_path(path)

    return await snapshot_progress.snapshot_progress_response(
        repo_type = "model",
        repo_id = repo_id,
        job_key = _download_job_key(repo_id, progress_variant),
        expected_bytes = expected_total,
        hf_token = hf_token,
        registry = _registry,
        metadata_resolver = _metadata_resolver,
        variant = progress_variant,
        variant_file_matcher = _variant_file_matcher,
        expected_files_resolver = _expected_files_resolver,
        manifest_accepts = _manifest_accepts,
        # A scoped worker without metadata writes no manifest.
        manifest_before_transfer = (
            progress_variant is not None and not progress_variant.startswith(_SCOPE_PREFIX)
        ),
    )


def _engram_table_paths(files) -> frozenset[str]:
    from core.inference.engram_tables import engram_table_precision
    return frozenset(f.path for f in files if engram_table_precision(f.path))


def _download_worker_live(key: str) -> bool:
    if _registry.get_job(key).state not in {"running", "cancelling"}:
        return False
    return not load_downloads.is_load_owned(_registry, key)


def _engram_progress_plan(
    repo_id: str,
    requirement,
    precision: str,
    *,
    table_shard_ok: bool = True,
):
    swapped = requirement.with_engram(precision)
    if swapped is requirement or not table_shard_ok:
        return swapped
    from core.inference.engram_tables import EngramTable, cached_table_path

    table = requirement.engram_table(precision)
    if table is None:
        return swapped
    found = cached_table_path(
        repo_id,
        EngramTable(precision, table.path, int(table.size or 0)),
    )
    if found and not Path(found).as_posix().endswith("/" + table.path):
        return swapped.without_engram_tables()
    return swapped


async def get_download_progress_response(
    repo_id: str,
    expected_bytes: int = 0,
    hf_token: Optional[str] = None,
    mlx_load: bool = False,
) -> dict:
    """Progress from completed blobs and .incomplete files; uses the caller's expected total when given."""
    if account_access.managed_account():
        await asyncio.to_thread(account_access.require_download_progress_access, _registry, repo_id)
        hf_token = account_access.account_hf_token(hf_token)
    if mlx_load:

        def _metadata(repo, token):
            total, hashes, _files = cache_inventory.get_mlx_load_plan_cached(repo, token)
            return total, hashes

        def _files(repo, token):
            return cache_inventory.get_mlx_load_plan_cached(repo, token)[2]

        return await snapshot_progress.snapshot_progress_response(
            repo_type = "model",
            repo_id = repo_id,
            job_key = _download_job_key(repo_id, "@mlx"),
            expected_bytes = 0,
            hf_token = hf_token,
            registry = _registry,
            metadata_resolver = _metadata,
            expected_files_resolver = _files,
            variant = "@mlx",
        )
    return await snapshot_progress.snapshot_progress_response(
        repo_type = "model",
        repo_id = repo_id,
        job_key = _download_job_key(repo_id, None),
        expected_bytes = expected_bytes,
        hf_token = hf_token,
        registry = _registry,
        metadata_resolver = cache_inventory.get_repo_snapshot_metadata_cached,
    )


registry = _registry
