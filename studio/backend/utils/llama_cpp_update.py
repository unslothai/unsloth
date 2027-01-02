# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
from concurrent.futures import Future
from contextlib import ExitStack, suppress
from pathlib import Path
from typing import Callable, Optional

import structlog

from utils.llama_cpp_freshness import (
    _INSTALL_MARKER_NAME,
    check_prebuilt_freshness,
    is_behind,
    latest_is_confirmed,
    latest_published_release,
    latest_release_assets,
    parse_base_build,
    read_install_marker,
    reset_caches,
    sizes_known,
    update_download_size_bytes,
)
from utils.llama_cpp_changelog import (
    changelog_for_update,
    release_page_url,
    unavailable_reason,
)
from utils.native_path_leases import child_env_without_native_path_secret
from utils.prebuilt import freshness_flow as _freshness_flow
from utils import binary_scan
from utils.prebuilt import single_flight
from utils.prebuilt import update_flow as _flow
from utils.prebuilt.llama_backend import (
    PARKABLE_BACKENDS,
    REQUESTABLE_BACKENDS,
    backend_cache_slot,
    environment_backend_override,
    marker_backend,
    marker_backend_request,
    normalize_backend,
    normalize_backend_request,
)
from utils.update_status import update_checks_disabled

logger = structlog.get_logger(__name__)

DEFAULT_PUBLISHED_REPO = "unslothai/llama.cpp"
_INSTALL_TIMEOUT_SECONDS = 1800
# install_llama_prebuilt.py EXIT_NO_SPACE: out of disk, retrying will not help.
_EXIT_NO_SPACE = 4
_EXIT_BACKEND_UNAVAILABLE = 5
# Prebuilt path failed; setup scripts source-build, but the in-app updater cannot.
_EXIT_FALLBACK = 2
# The install folder is in use, so the installer left it as it was.
_EXIT_BUSY = 3
# Must match UNSLOTH_LLAMA_CPP_PATH in docker/Dockerfile.
_DOCKER_LLAMA_DIR = Path("/opt/unsloth/llama.cpp")
_DOCKER_PERSISTENCE_NOTE = (
    "In Docker this update lasts until the container is recreated. Pull a newer image, or "
    "mount a volume on /opt/unsloth/llama.cpp, to keep it."
)


class _LlamaPhaseError(RuntimeError):
    """A llama phase failed after possibly unloading the active runtime."""

    def __init__(self, message: str, *, reload_required: bool):
        super().__init__(message)
        self.reload_required = reload_required


_JOB_RUNNING = _flow.JOB_RUNNING
_JOB_SUCCESS = _flow.JOB_SUCCESS
_JOB_ERROR = _flow.JOB_ERROR

_job_lock = threading.Lock()
# _operation_lock spans the whole operation; never hold _job_lock across network work.
_operation_lock = threading.Lock()
_job: dict = _flow.new_job()
_ALREADY_RUNNING_MESSAGE = "Another Unsloth optimized llama.cpp install is already running."

_utcnow = _flow.utcnow
_is_external_link = _flow.is_external_link
_rocm_install_args = _flow.rocm_install_args


def _find_binary() -> Optional[str]:
    """Lazy import keeps the heavy inference module off this import path."""
    try:
        from core.inference.llama_cpp import LlamaCppBackend
        return LlamaCppBackend._find_llama_server_binary()
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug("llama update: binary discovery failed", error = str(exc))
        return None


def _docker_persistence_note(install_dir: Path) -> Optional[str]:
    try:
        from utils.paths.file_manager import _in_container

        if not _in_container():
            return None
        resolved = Path(os.path.realpath(install_dir))
        if resolved != _DOCKER_LLAMA_DIR or os.path.ismount(resolved):
            return None
    except Exception:  # pragma: no cover - defensive
        return None
    return _DOCKER_PERSISTENCE_NOTE


def _install_dir_for(binary_path: Optional[str]) -> Optional[Path]:
    return _flow.install_dir_for(binary_path, marker_name = _INSTALL_MARKER_NAME)


def _installer_script() -> Optional[Path]:
    return _flow.find_installer_script(
        env_var = "UNSLOTH_LLAMA_INSTALLER", script_name = "install_llama_prebuilt.py"
    )


_resolve_memo: dict = {}


def _resolve_prebuilt_for_host(*, force_refresh: bool = False) -> Optional[dict]:
    """Fail-open: any error returns None so a source build never blocks the app."""
    return _flow.resolve_prebuilt_for_host(
        force_refresh = force_refresh,
        memo = _resolve_memo,
        installer_script = lambda: _installer_script(),
        log_message = "llama update: resolve-prebuilt failed",
    )


def _version_output(binary: str) -> Optional[str]:
    try:
        from core.inference.llama_cpp import LlamaCppBackend

        env = child_env_without_native_path_secret()
        LlamaCppBackend._drop_empty_llama_args(env)
        proc = subprocess.run(
            [binary, "--version"],
            capture_output = True,
            text = True,
            encoding = "utf-8",
            errors = "replace",
            timeout = 20,
            env = env,
        )
    except Exception:  # pragma: no cover - defensive
        return None
    if proc.returncode != 0:
        return None  # a failed run is retried, never kept
    return "\n".join((proc.stderr or "", proc.stdout or ""))


def _installed_build_number(binary: Optional[str]) -> Optional[int]:
    """A build <= 1 (shallow source build, #12798) is recovered from the checkout's bNNNN tag."""
    if not binary:
        return None
    output = binary_scan.probe(
        binary, "llama_server_version", lambda: _version_output(binary), keep = bool
    )
    if not output:
        return None
    m = re.search(r"version:[^\r\n]*\bbuild\s+(\d+)\b", output)
    if not m:
        m = re.search(r"version:\s*(\d+)\b(?!\.)", output)
    if m and int(m.group(1)) > 1:
        return int(m.group(1))
    commit = re.search(r"version:[^\r\n]*\bcommit\s+([0-9a-fA-F]{7,64})\b", output) or re.search(
        r"version:\s*\d+\s*\(([0-9a-fA-F]{7,64})\)", output
    )
    return _checkout_tag_build(binary, commit.group(1)) if commit else None


def _checkout_tag_build(binary: str, reported_commit: str) -> Optional[int]:
    """FETCH_HEAD alone records setup.ps1's shallow tag fetch; binary commit must prefix HEAD."""
    # A loose ref replaces its packed entry, as in git.
    tags: dict[str, set[str]] = {}
    packed: dict[str, str] = {}
    try:
        git_dir = next(
            (p / ".git" for p in list(Path(binary).parents)[:5] if (p / ".git").exists()), None
        )
        if git_dir is None or not git_dir.is_dir():
            return None
        head = (git_dir / "HEAD").read_text(encoding = "utf-8").strip()
        packed_refs = git_dir / "packed-refs"
        if packed_refs.is_file():
            last_tag = None
            for line in packed_refs.read_text(encoding = "utf-8").splitlines():
                if line.startswith("^"):
                    if last_tag:
                        tags[last_tag].add(line[1:].strip())
                    continue
                parts = line.split()
                last_tag = None
                if len(parts) == 2 and not line.startswith("#"):
                    packed[parts[1]] = parts[0]
                    if parts[1].startswith("refs/tags/"):
                        last_tag = parts[1][len("refs/tags/") :]
                        tags[last_tag] = {parts[0]}
        if head.startswith("ref:"):
            ref = head[4:].strip()
            loose = git_dir / ref
            head = (
                loose.read_text(encoding = "utf-8").strip()
                if loose.is_file()
                else packed.get(ref, "")
            )
        tags_dir = git_dir / "refs" / "tags"
        if tags_dir.is_dir():
            for f in tags_dir.iterdir():
                if f.is_file():
                    tags[f.name] = {f.read_text(encoding = "utf-8").strip()}
        fetch_head = git_dir / "FETCH_HEAD"
        if fetch_head.is_file():
            for line in fetch_head.read_text(encoding = "utf-8").splitlines():
                fm = re.match(r"([0-9a-fA-F]{40,64})\t[^\t]*\ttag '([^']+)'", line)
                if fm:
                    tags.setdefault(fm.group(2), set()).add(fm.group(1))
    except (OSError, UnicodeDecodeError, ValueError):
        return None
    head = head.lower()
    if not re.fullmatch(r"[0-9a-f]{40,64}", head):
        return None
    if not head.startswith(reported_commit.lower()):
        return None
    builds = [
        int(tm.group(1))
        for name, shas in tags.items()
        if head in {sha.lower() for sha in shas} and (tm := re.fullmatch(r"b([0-9]{1,9})", name))
    ]
    builds = [n for n in builds if n > 1]
    return max(builds) if builds else None


def get_installed_llama_version() -> Optional[str]:
    """Prefers release_tag, which keeps the -mix- suffix that the update banner compares (#6219)."""
    binary = _find_binary()
    marker = read_install_marker(binary)
    if marker:
        tag = marker.get("release_tag") or marker.get("tag")
        if tag:
            return tag
    # No --version exec during an update: on Windows it can make the installer's os.replace fail.
    with _job_lock:
        job_running = _job["state"] == _JOB_RUNNING
    if job_running:
        return None
    n = _installed_build_number(binary)
    return f"b{n}" if n is not None else None


def _llama_install_root(binary: Optional[str]) -> Optional[Path]:
    return _flow.managed_install_root(
        binary,
        marker_root = _install_dir_for(binary),
        server_path_var = "LLAMA_SERVER_PATH",
        cpp_path_var = "UNSLOTH_LLAMA_CPP_PATH",
        dir_name = "llama.cpp",
    )


def _source_build_status(binary: str, *, force_refresh: bool) -> Optional[dict]:
    res = _resolve_prebuilt_for_host(force_refresh = force_refresh)
    if not res or not res.get("prebuilt_available"):
        return None
    # Compare --version's build with the base llama_tag; release_tag may be a mix or fork wrapper.
    base_tag = res.get("llama_tag") or res.get("release_tag")
    release_tag = res.get("release_tag")
    if not base_tag:
        return None
    # An unmanaged install root means an apply would not take effect, so do not offer.
    if _llama_install_root(binary) is None:
        return None
    installed_build = _installed_build_number(binary)
    latest_build = parse_base_build(base_tag)
    # A same-base mix adds patches, so it is newer; the bNNNN anchor excludes fork wrapper tags.
    latest_is_mix = (
        isinstance(release_tag, str)
        and latest_build is not None
        and parse_base_build(release_tag) == latest_build
        and release_tag.strip() != f"b{latest_build}"
    )
    if installed_build is None or latest_build is None:
        # An unknown version counts as behind, so source builds are still offered the prebuilt.
        update_available = True
    elif installed_build < latest_build:
        update_available = True
    elif installed_build == latest_build:
        update_available = latest_is_mix
    else:
        # Source build newer than the latest prebuilt: downgrade guard.
        update_available = False
    latest = release_tag if latest_is_mix else base_tag
    update_size_bytes = None
    if update_available:
        asset_name = res.get("asset")
        if isinstance(asset_name, str) and asset_name:
            try:
                assets = latest_release_assets(res.get("repo"), force_refresh = force_refresh)
                if assets:
                    update_size_bytes = assets.get(asset_name)
            except Exception as exc:  # pragma: no cover - network defensive
                logger.debug("llama update: source-build size lookup failed", error = str(exc))
    with _job_lock:
        job = dict(_job)
    return {
        "supported": True,
        "update_available": update_available,
        "stale": False,
        "installed_tag": (f"b{installed_build}" if installed_build else None),
        "latest_tag": latest,
        "published_repo": res.get("repo"),
        "installed_at_utc": None,
        "age_days": None,
        "source_build": True,
        "update_size_bytes": update_size_bytes,
        "job": job,
    }


def _active_install_is_local_link(binary: Optional[str]) -> bool:
    return _flow.active_install_is_local_link(binary, dir_name = "llama.cpp")


def _studio_custom_path_active() -> bool:
    try:
        from utils.llama_cpp_path_settings import custom_llama_cpp_path_source
        return custom_llama_cpp_path_source() == "studio"
    except Exception:
        return False


def _local_link_status() -> dict:
    return _flow.local_link_status(_job, _job_lock)


def _whisper_chain_status(
    *, force_refresh: bool = False, paired_llama_will_update: bool = False
) -> Optional[dict]:
    """Fail-open: whisper must never break the llama status or apply."""
    try:
        from utils import whisper_cpp_update
        return whisper_cpp_update.chained_phase_plan(
            force_refresh = force_refresh,
            paired_llama_will_update = paired_llama_will_update,
        )
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug("llama update: whisper piggyback probe failed", error = str(exc))
        return None


def _merge_whisper_status(status: dict, *, force_refresh: bool = False) -> dict:
    """whisper stays out of update_available here; _settle_whisper_rider decides that."""
    status["llama_update_available"] = bool(status.get("update_available"))
    plan = _whisper_chain_status(
        force_refresh = force_refresh,
        paired_llama_will_update = status["llama_update_available"],
    )
    if plan is None:
        status["whisper"] = None
        status["update_component"] = "llama" if status["llama_update_available"] else None
        return status
    sub = plan.get("status") or {}
    status["whisper"] = {
        "update_available": bool(plan.get("update_available")),
        "installed_tag": sub.get("installed_tag"),
        "latest_tag": sub.get("latest_tag"),
        "update_size_bytes": sub.get("update_size_bytes"),
        "skip_reason": plan.get("skip_reason"),
    }
    if plan.get("update_available") and sub.get("withdrawn"):
        status["whisper"]["withdrawn"] = True
    status["update_component"] = "llama" if status["llama_update_available"] else None
    return status


def _whisper_retry_owed() -> bool:
    with _job_lock:
        phases = _job.get("phases") or {}
    return (phases.get("whisper") or {}).get("state") == _flow.PHASE_ERROR


def _settle_whisper_rider(status: dict) -> dict:
    """List a pending whisper.cpp release only beside a llama.cpp, backend or audio.cpp update, to retry a failed whisper phase, or to leave a withdrawn release."""
    whisper = status.get("whisper")
    if not whisper or not whisper.get("update_available"):
        return status
    if status.get("update_available") or status.get("backend_migration_available"):
        return status
    if whisper.get("withdrawn") or _whisper_retry_owed():
        status["update_available"] = True
        status["update_component"] = "whisper"
        return status
    whisper["update_available"] = False
    whisper["skip_reason"] = "waits_for_llama"
    return status


def _audio_chain_status(*, force_refresh: bool = False) -> Optional[dict]:
    try:
        from utils import audio_cpp_update
        return audio_cpp_update.chained_phase_plan(force_refresh = force_refresh)
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug("llama update: audio.cpp probe failed", error = str(exc))
        return None


def _merge_audio_status(status: dict, *, force_refresh: bool = False) -> dict:
    plan = _audio_chain_status(force_refresh = force_refresh)
    if plan is None:
        status["audio"] = None
        return status
    sub = plan.get("status") or {}
    audio_update_available = bool(plan.get("update_available"))
    status["audio"] = {
        "update_available": audio_update_available,
        "installed_tag": sub.get("installed_tag"),
        "latest_tag": sub.get("latest_tag"),
        "update_size_bytes": sub.get("update_size_bytes"),
        "skip_reason": plan.get("skip_reason"),
    }
    if audio_update_available and sub.get("withdrawn"):
        status["audio"]["withdrawn"] = True
    if audio_update_available:
        status["update_available"] = True
        if status.get("update_component") is None:
            status["update_component"] = "audio"
    return status


def get_update_status(*, force_refresh: bool = False) -> dict:
    """force_refresh bypasses the 24h release cache."""
    with _freshness_flow.shared_release_fetches():
        status = _llama_only_status(force_refresh = force_refresh)
        status = _merge_whisper_status(status, force_refresh = force_refresh)
        status = _merge_audio_status(status, force_refresh = force_refresh)
    return _settle_whisper_rider(status)


def get_update_changelog(
    *,
    force_refresh: bool = False,
    installed_tag: Optional[str] = None,
    latest_tag: Optional[str] = None,
) -> dict:
    """Kept off the polled status endpoint because it costs two release lookups."""
    empty = {
        "matched": False,
        "installed_tag": None,
        "latest_tag": None,
        "changes": [],
        "total_changes": 0,
        "truncated": False,
        "release_url": None,
        "error": None,
    }
    binary = _find_binary()
    if _studio_custom_path_active() or _active_install_is_local_link(binary):
        return empty
    marker = read_install_marker(binary)
    if not marker:
        return empty
    repo = marker.get("published_repo") or DEFAULT_PUBLISHED_REPO
    installed_full = marker.get("release_tag") or marker.get("tag")
    # No force_refresh here: it could move latest to a release the banner has not adopted and would reject.
    freshness = check_prebuilt_freshness(binary)
    latest = freshness.get("latest_tag")
    empty["installed_tag"] = freshness.get("installed_tag")
    empty["latest_tag"] = latest
    if (
        not freshness.get("behind")
        or freshness.get("withdrawn")
        or not installed_full
        or not latest
    ):
        return empty
    # While the install matches, use the caller's pair: other forced checks move latest and the UI rejects a mismatch.
    if latest_tag and installed_tag and installed_tag == empty["installed_tag"]:
        latest = latest_tag
        empty["latest_tag"] = latest
    empty["release_url"] = release_page_url(repo, latest)
    try:
        result = changelog_for_update(
            repo,
            installed_full,
            latest,
            force_refresh = force_refresh,
        )
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug("llama changelog comparison failed", error = str(exc))
        result = None
    if result is None:
        try:
            empty["error"] = unavailable_reason(repo, installed_full, latest)
        except Exception as exc:  # pragma: no cover - defensive
            logger.debug("llama changelog reason lookup failed", error = str(exc))
            empty["error"] = "release_notes_unavailable"
        return empty
    return {**empty, **result, "matched": True}


def _llama_only_status(
    *, force_refresh: bool = False, allow_source_probe_while_running: bool = False
) -> dict:
    binary = _find_binary()
    # A Settings-selected path is user-managed, even with an Unsloth marker: never replace it.
    if _studio_custom_path_active():
        return _local_link_status()
    # A --with-llama-cpp-dir link is the user's tree: never replace it; bail before network work.
    if _active_install_is_local_link(binary):
        return _local_link_status()
    marker = read_install_marker(binary)
    checks_disabled = update_checks_disabled()

    with _job_lock:
        job_running = _job["state"] == _JOB_RUNNING

    # Skip during updates: exec'ing a half-swapped binary can break os.replace on Windows.
    if (
        marker is None
        and binary is not None
        and not checks_disabled
        and (not job_running or allow_source_probe_while_running)
    ):
        src = _source_build_status(binary, force_refresh = force_refresh)
        if src is not None:
            return src

    repo = (marker or {}).get("published_repo") or DEFAULT_PUBLISHED_REPO

    if force_refresh and repo and not checks_disabled:
        try:
            latest_published_release(repo, force_refresh = True)
        except Exception as exc:  # pragma: no cover - network defensive
            logger.debug("llama update: force refresh failed", error = str(exc))

    freshness = check_prebuilt_freshness(binary)
    installed = freshness.get("installed_tag")
    latest = freshness.get("latest_tag")
    # `behind` guards on base build, so lagging or mix-tagged latest shows no false update.
    update_available = bool(freshness.get("has_marker") and freshness.get("behind"))

    update_size_bytes = None
    if update_available and (not freshness.get("withdrawn") or force_refresh or sizes_known(repo)):
        try:
            update_size_bytes = update_download_size_bytes(
                marker,
                latest,
                freshness.get("published_repo") or repo,
                force_refresh = force_refresh,
            )
        except Exception as exc:  # pragma: no cover - network defensive
            logger.debug("llama update: size lookup failed", error = str(exc))

    to_backend = (
        None
        if job_running or update_available or checks_disabled
        else _pending_backend_migration(binary, marker, force_refresh = force_refresh)
    )

    with _job_lock:
        job = dict(_job)

    return {
        "supported": bool(freshness.get("has_marker")),
        "update_available": update_available,
        "withdrawn": bool(freshness.get("withdrawn")),
        "stale": bool(freshness.get("stale")),
        "installed_tag": installed,
        "latest_tag": latest,
        "published_repo": freshness.get("published_repo") or repo,
        "installed_at_utc": freshness.get("installed_at_utc"),
        "age_days": freshness.get("age_days"),
        "source_build": False,
        "update_size_bytes": update_size_bytes,
        "backend_migration_available": to_backend is not None,
        "from_backend": marker_backend(marker) if to_backend else None,
        "to_backend": to_backend,
        "job": job,
    }


_backends_memo: dict = {}


def _resolve_backends_for_host(
    install_dir: Optional[Path],
    *,
    force_refresh: bool = False,
    published_repo: Optional[str] = None,
    rocm_gfx: Optional[str] = None,
    max_age: Optional[float] = None,
) -> Optional[dict]:
    """rocm_gfx replays the marker's arch, else "auto" may resolve to CPU where only Windows setup could infer it."""
    args: list[str] = []
    if install_dir is not None:
        args.extend(("--install-dir", str(install_dir)))
    if published_repo:
        args.extend(("--published-repo", published_repo))
    return _flow.resolve_prebuilt_for_host(
        force_refresh = force_refresh,
        memo = _backends_memo,
        installer_script = lambda: _installer_script(),
        log_message = "llama backend: resolve-backends failed",
        mode = ("--resolve-backends", "latest"),
        extra_args = tuple(args),
        extra_env = {"UNSLOTH_ROCM_GFX_REMEMBERED": rocm_gfx} if rocm_gfx else None,
        **({"max_age": max_age} if max_age is not None else {}),
    )


def _switch_support(binary: Optional[str], marker: Optional[dict]) -> Optional[str]:
    if _studio_custom_path_active():
        return "custom_path"
    if binary is None:
        return "not_installed"
    if _active_install_is_local_link(binary):
        return "local_link"
    if marker is None:
        return "source_build"
    if _install_dir_for(binary) is None:
        return "no_install_dir"
    return None


def _env_backend_override() -> Optional[str]:
    return environment_backend_override(
        os.environ.get("UNSLOTH_LLAMA_CPP_BACKEND"),
        os.environ.get("UNSLOTH_FORCE_VULKAN"),
    )


def _parked_builds(install_dir: Optional[Path]) -> set[tuple]:
    parked = set()
    if install_dir is None:
        return parked
    for backend in PARKABLE_BACKENDS:
        try:
            marker = json.loads(
                (backend_cache_slot(install_dir, backend) / _INSTALL_MARKER_NAME).read_text(
                    encoding = "utf-8"
                )
            )
        except (OSError, ValueError):
            continue
        if isinstance(marker, dict):
            parked.add((marker.get("asset"), marker.get("release_tag") or marker.get("tag")))
    return parked


def _backend_options(
    resolved: Optional[dict],
    assets: Optional[dict] = None,
    parked: frozenset = frozenset(),
) -> list[dict]:
    options = []
    for entry in (resolved or {}).get("backends") or []:
        # Options must be switchable; actual-only backends (metal, sycl) surface as resolved_backend.
        backend = normalize_backend_request(entry.get("backend"))
        if backend is None:
            continue
        asset = entry.get("asset")
        options.append(
            {
                "backend": backend,
                "available": bool(entry.get("available")),
                "unavailable_reason": entry.get("reason"),
                "unavailable_detail": entry.get("detail"),
                "unavailable_hint": entry.get("hint"),
                "resolved_backend": normalize_backend(entry.get("resolved_backend")),
                "release_tag": entry.get("release_tag"),
                "download_size_bytes": (
                    (assets or {}).get(asset)
                    if asset and (asset, entry.get("release_tag")) not in parked
                    else None
                ),
            }
        )
    return options


_BACKEND_GPU_VENDOR = {"cuda": "nvidia", "rocm": "amd"}


def _explain_unavailable_options(options: list[dict]) -> None:
    from utils.hardware.amd import rocm_runtime_blocker
    from utils.llama_cpp_path_settings import host_gpu_vendors

    vendors = None
    try:
        vendors = host_gpu_vendors(reachable = False)
    except Exception as exc:  # pragma: no cover - probe defensive
        logger.debug("llama backend: GPU vendor probe failed", error = str(exc))
    for option in options:
        if option["available"]:
            option["unavailable_hint"] = None
            option["applies_to_host"] = True
            continue
        backend = option["backend"]
        if backend in ("auto", "cpu"):
            applies = True
        elif backend == "vulkan":
            applies = bool(vendors)
        else:
            # A CUDA hint means nvidia-smi answered, so it counts even with no device node for the card (WSL2).
            applies = bool(option["unavailable_hint"]) or (
                vendors is not None and _BACKEND_GPU_VENDOR.get(backend) in vendors
            )
        option["applies_to_host"] = applies
        if applies and backend == "rocm":
            try:
                blocker = rocm_runtime_blocker()
            except Exception as exc:  # pragma: no cover - probe defensive
                logger.debug("llama backend: ROCm blocker probe failed", error = str(exc))
                blocker = None
            if blocker is not None:
                option["unavailable_reason"], option["unavailable_hint"] = blocker


def _selection_applied(
    backend_request: str, installed_backend: Optional[str], options: list[dict]
) -> bool:
    """A concrete choice is kept even if unmet (#11143): applied only if that backend is installed, or it is unknown."""
    if backend_request != "auto":
        return installed_backend is None or installed_backend == backend_request
    auto = next((option for option in options if option["backend"] == "auto"), None)
    if not auto or not auto.get("available"):
        return True
    resolved = auto.get("resolved_backend")
    return resolved is None or installed_backend is None or resolved == installed_backend


def _remembered_rocm_gfx(marker: Optional[dict]) -> Optional[str]:
    """The marker lacks rocm_gfx if the probe named no arch; the asset name still shows it."""
    recorded = (marker or {}).get("rocm_gfx")
    if recorded:
        return recorded
    args = _flow.rocm_install_args((marker or {}).get("asset"))
    return args[1] if len(args) == 2 and args[0] == "--rocm-gfx" else None


def _pending_backend_migration(
    binary: Optional[str],
    marker: Optional[dict],
    *,
    force_refresh: bool = False,
) -> Optional[str]:
    """Never offers to undo a concrete backend choice made by hand."""
    if marker is None or _switch_support(binary, marker) is not None:
        return None
    _override = _env_backend_override()
    if _override is not None and _override != "auto":
        # An env-forced backend blocks the offer; "auto" asks for the detection the migration re-applies.
        return None
    if marker_backend_request(marker) != "auto":
        return None
    repo = marker.get("published_repo") or DEFAULT_PUBLISHED_REPO
    resolved = _resolve_backends_for_host(
        _install_dir_for(binary),
        force_refresh = force_refresh,
        published_repo = repo,
        rocm_gfx = _remembered_rocm_gfx(marker),
    )
    if not resolved:
        return None
    options = _backend_options(resolved)
    if _selection_applied("auto", marker_backend(marker), options):
        return None
    auto = next((option for option in options if option["backend"] == "auto"), None)
    target = (auto or {}).get("resolved_backend")
    if target == "cpu" and marker_backend(marker) not in (None, "cpu"):
        # An empty probe can look like a lost GPU, so never offer to move a GPU install to CPU.
        return None
    return target


_BACKEND_STATUS_MAX_AGE_CAP_SECONDS = 300.0


def get_backend_status(*, force_refresh: bool = False, max_age: Optional[float] = None) -> dict:
    """max_age (forced refresh only) reuses a resolve at most that old, in seconds."""
    if max_age is not None:
        max_age = max(0.0, min(float(max_age), _BACKEND_STATUS_MAX_AGE_CAP_SECONDS))
    reuse = {"max_age": max_age} if force_refresh and max_age else {}
    binary = _find_binary()
    marker = read_install_marker(binary)
    unsupported = _switch_support(binary, marker)
    with _job_lock:
        job = dict(_job)
    status: dict = {
        "supported": unsupported is None,
        "reason": unsupported,
        "env_backend": _env_backend_override(),
        "backend": marker_backend(marker),
        "backend_request": marker_backend_request(marker),
        # An unresolved status must not invite an apply.
        "selection_applied": True,
        "installed_tag": (marker or {}).get("release_tag") or (marker or {}).get("tag"),
        "options": [],
        "job": job,
    }
    if unsupported is not None:
        return status
    if update_checks_disabled():
        status["supported"] = False
        status["reason"] = "update_checks_disabled"
        return status
    if job["state"] == _JOB_RUNNING:
        return status
    repo = (marker or {}).get("published_repo") or DEFAULT_PUBLISHED_REPO
    resolved = _resolve_backends_for_host(
        _install_dir_for(binary),
        force_refresh = force_refresh,
        published_repo = repo,
        # Without the remembered arch, an AMD box with no probes reads as CPU-only.
        rocm_gfx = _remembered_rocm_gfx(marker),
        **reuse,
    )
    if not resolved:
        status["reason"] = "unresolved"
        status["supported"] = False
        return status
    assets = None
    try:
        assets = latest_release_assets(repo, force_refresh = force_refresh, **reuse)
    except Exception as exc:  # pragma: no cover - network defensive
        logger.debug("llama backend: asset size lookup failed", error = str(exc))
    options = _backend_options(resolved, assets, _parked_builds(_install_dir_for(binary)))
    _explain_unavailable_options(options)
    status["options"] = options
    status["selection_applied"] = _selection_applied(
        status["backend_request"], status["backend"], options
    )
    return status


def _run_llama_phase(
    install_dir: Path,
    repo: str,
    asset: Optional[str],
    script: Path,
    pin_release_tag: Optional[str],
    set_progress,
    llama_backend: Optional[str] = None,
    rocm_gfx: Optional[str] = None,
    backend_request: Optional[str] = None,
    migration_target: Optional[str] = None,
    withdrawn: bool = False,
) -> dict:
    """pin_release_tag installs that exact release instead of re-resolving "latest"."""
    backend = None
    marked = []
    model_was_active = False
    snapshot = None
    mtmd_guard = ExitStack()
    runtime_replaced = False
    # The installer can exit 0 after keeping the old tree, so compare tags afterwards.
    prior_marker = read_install_marker(_find_binary())
    prior_tag = (prior_marker or {}).get("release_tag") or (prior_marker or {}).get("tag")
    try:
        try:
            from routes.inference import get_llama_cpp_backend
            backend = get_llama_cpp_backend()
        except Exception as exc:
            logger.debug(
                "llama update: backend unavailable, skipping load coordination", error = str(exc)
            )
            backend = None

        if backend is not None:
            try:
                with backend._serial_load_lock:
                    backend._llama_update_in_progress = True
                    if getattr(backend, "is_active", False):
                        model_was_active = True
                        snapshot = _capture_reload_snapshot(backend)
                        backend.unload_model()
            except Exception as exc:
                logger.debug("llama update: load coordination failed", error = str(exc))
        from core.inference import model_slots

        # Each kept model's in-flight load drains under its own lock.
        for slot in list(model_slots.slots):
            with slot.llama._serial_load_lock:
                slot.llama._llama_update_in_progress = True
            marked.append(slot.llama)
        try:
            if model_slots.unload_llama_slots(strict = True):
                model_was_active = True
                snapshot = None
        except RuntimeError:
            # A surviving kept server would run from, or lock, the tree being replaced.
            model_was_active = True
            raise

        # The mtmd sidecar runs from this tree: it locks the exe on Windows and could load a half-swapped install.
        model_was_active = _block_mtmd_sidecar(mtmd_guard) or model_was_active
        model_was_active = _block_prompt_upsampler(mtmd_guard) or model_was_active
        # Always set, even to None, so a stale snapshot from an earlier job never reloads.
        if snapshot is not None and _reload_loop is None:
            snapshot = None
        _set_pending_reload(snapshot)

        cmd = [
            sys.executable,
            str(script),
            "--install-dir",
            str(install_dir),
            "--llama-tag",
            "latest",
            "--published-repo",
            repo,
        ]
        if pin_release_tag:
            cmd.extend(["--published-release-tag", pin_release_tag])
        cmd.extend(_rocm_install_args(asset))
        if backend_request is not None:
            cmd.extend(["--llama-backend", backend_request])
        logger.info("llama update: installing", cmd = " ".join(cmd))
        env = dict(os.environ, UNSLOTH_PROGRESS_PERCENT_STEP = "5")
        if backend_request is not None:
            env.pop("UNSLOTH_FORCE_VULKAN", None)
            env["UNSLOTH_LLAMA_CPP_BACKEND"] = backend_request
        # Vulkan asset names carry no arch; replay gfx for "auto" only, else it could assert ROCm on a removed GPU.
        if rocm_gfx and llama_backend == "auto":
            env["UNSLOTH_ROCM_GFX_REMEMBERED"] = rocm_gfx
        if (
            backend_request is not None
            and pin_release_tag
            and (prior_marker or {}).get("release_pinned")
        ):
            env["UNSLOTH_LLAMA_RELEASE_TAG"] = pin_release_tag
        installer_reasons: list[str] = []
        runs_on_cpu = _flow.stream_installer(
            cmd,
            env,
            set_progress = set_progress,
            timeout_seconds = _INSTALL_TIMEOUT_SECONDS,
            reasons = installer_reasons,
        )

        reset_caches(drop_disk = True)
        single_flight.invalidate(_backends_memo)
        try:
            latest_published_release(repo, force_refresh = True)
        except Exception as exc:  # pragma: no cover - network defensive
            logger.debug("llama update: post-install freshness refresh failed", error = str(exc))
        new_marker = read_install_marker(_find_binary())
        new_tag = (new_marker or {}).get("release_tag") or (new_marker or {}).get("tag")
        new_backend = marker_backend(new_marker)
        new_backend_request = marker_backend_request(new_marker)

        new_repo = (new_marker or {}).get("published_repo")
        if pin_release_tag and backend_request is not None:
            if new_repo != repo or new_tag != pin_release_tag:
                raise RuntimeError(
                    "backend switch must preserve "
                    f"{repo}@{pin_release_tag}, but installer produced "
                    f"{new_repo or 'an unknown repository'}@{new_tag or 'an unknown release'}"
                )
        elif pin_release_tag and new_tag and new_repo == repo and new_tag != pin_release_tag:
            raise RuntimeError(f"pinned release {pin_release_tag} but installer produced {new_tag}")

        if backend_request is not None:
            if new_backend is None:
                raise RuntimeError(
                    f"requested {backend_request} but the installed backend is unknown"
                )
            if new_backend_request != backend_request:
                raise RuntimeError(
                    f"requested {backend_request} but the installer recorded "
                    f"{new_backend_request or 'an unknown selection'}"
                )
            if backend_request != "auto" and new_backend != backend_request:
                raise RuntimeError(
                    f"requested {backend_request} but the installer produced "
                    f"{new_backend or 'an unknown backend'}"
                )

        kept_existing = backend_request is None and new_tag is not None and new_tag == prior_tag
        # Same release and backend is the same build, so HIP graphs stay off.
        runtime_replaced = not (
            new_tag is not None
            and new_tag == prior_tag
            and new_backend is not None
            and new_backend == marker_backend(prior_marker)
        )
        # An "auto" migration can land back on the old backend, which must not read as applied.
        migration_kept = bool(migration_target) and new_backend != migration_target
        # A plain update re-runs detection and may switch backends (#24472), so report it.
        prior_backend = marker_backend(prior_marker)
        backend_moved = (
            backend_request is None
            and not migration_target
            and prior_backend is not None
            and new_backend is not None
            and new_backend != prior_backend
        )
        if backend_moved:
            logger.warning(
                "llama update: automatic backend selection changed the llama.cpp backend",
                from_backend = prior_backend,
                to_backend = new_backend,
                to_tag = new_tag,
            )
        logger.info(
            "llama update: success",
            to_tag = new_tag,
            backend = new_backend,
            kept_existing = kept_existing,
            migration_applied = None if not migration_target else not migration_kept,
        )
        reload_hint = (
            " Reload your model to use it." if model_was_active and snapshot is None else ""
        )
        if migration_kept:
            message = (
                f"Unsloth optimized llama.cpp could not be moved to {migration_target} right now, so the "
                f"existing {new_backend or 'installed'} build was kept. Try again later."
            )
        elif backend_request is not None:
            message = (
                "Unsloth optimized llama.cpp is now running on "
                f"{new_backend or backend_request}.{reload_hint}"
            )
        elif kept_existing:
            reason = installer_reasons[-1] if installer_reasons else ""
            reason = " ".join(reason.split()).rstrip(". ")
            if len(reason) > 300:
                reason = reason[:297] + "..."
            reason_text = f" Reason: {reason}." if reason else ""
            message = (
                f"Unsloth optimized llama.cpp could not be updated right now, so the existing {new_tag} "
                f"install was kept.{reason_text} Try again later."
            )
        else:
            message = (
                f"Unsloth optimized llama.cpp is back on {new_tag}, because {prior_tag} has a fault "
                f"and was taken back.{reload_hint}"
                if withdrawn
                else f"Updated Unsloth optimized llama.cpp to {new_tag}.{reload_hint}"
            )
            if backend_moved:
                _names = {"cuda": "CUDA", "rocm": "ROCm", "vulkan": "Vulkan", "cpu": "CPU"}
                _was = _names.get(prior_backend, prior_backend)
                message += (
                    f" Automatic backend selection moved Unsloth optimized llama.cpp from {_was} to "
                    f"{_names.get(new_backend, new_backend)}; choose {_was} in Settings to "
                    "switch back."
                )
            docker_note = _docker_persistence_note(install_dir)
            if docker_note:
                message += f" {docker_note}"
        if runs_on_cpu:
            logger.warning(
                "llama update: CUDA runtime missing, llama.cpp runs on the CPU", to_tag = new_tag
            )
            message += (
                " The CUDA runtime Unsloth optimized llama.cpp needs could not be installed, so it will run on the "
                "CPU. Use Repair installation in Settings in the desktop app, or re-run the "
                "Unsloth installer."
            )
        return {
            "runs_on_cpu": bool(runs_on_cpu),
            "to_tag": new_tag,
            "backend": new_backend,
            "reload_required": model_was_active,
            "kept_existing": kept_existing,
            "migration_applied": None if not migration_target else not migration_kept,
            "message": message,
        }
    except _flow.InstallerExit as exc:
        if exc.returncode == _EXIT_NO_SPACE:
            logger.warning("llama update: out of disk space")
            raise _LlamaPhaseError(
                "Not enough disk space to install Unsloth optimized llama.cpp. Free up space or point "
                "UNSLOTH_STUDIO_HOME/TMPDIR at a larger volume, then retry.",
                reload_required = model_was_active,
            ) from exc
        if exc.returncode == _EXIT_BUSY:
            logger.warning("llama update: install folder in use", error = str(exc))
            message = str(exc)
            detail = message.split(": ", 1)[-1] if ": " in message else message
            raise _LlamaPhaseError(
                "Could not update Unsloth optimized llama.cpp because its install folder is in use, so the "
                "existing install was kept. Stop anything else running llama.cpp, then try "
                f"again. {detail}",
                reload_required = model_was_active,
            ) from exc
        if exc.returncode == _EXIT_BACKEND_UNAVAILABLE:
            failed_backend = backend_request or _env_backend_override()
            backend_label = (
                f"{failed_backend} "
                if failed_backend is not None and failed_backend != "auto"
                else ""
            )
            logger.warning(
                "llama update: backend unavailable",
                backend = failed_backend,
                error = str(exc),
            )
            raise _LlamaPhaseError(
                f"Could not install the {backend_label}Unsloth optimized llama.cpp build on this machine. "
                "The installed backend was kept.",
                reload_required = model_was_active,
            ) from exc
        if exc.returncode == _EXIT_FALLBACK:
            message = str(exc)
            # Exit 2 also covers failures that GH_TOKEN cannot fix.
            if _flow.is_github_rate_limit_text(message):
                token_present = _flow.github_token_present(env)
                logger.warning("llama update: GitHub rate limit", authenticated = token_present)
                advice = (
                    "Wait for the limit to reset and try again."
                    if token_present
                    else "Set GH_TOKEN or GITHUB_TOKEN in your environment and try again."
                )
                raise _LlamaPhaseError(
                    "Could not update Unsloth optimized llama.cpp: GitHub is rate-limiting release downloads. "
                    f"{advice}",
                    reload_required = model_was_active,
                ) from exc
            logger.warning("llama update: prebuilt fallback", error = message)
            detail = message.split(": ", 1)[-1] if ": " in message else message
            raise _LlamaPhaseError(
                f"Could not update Unsloth optimized llama.cpp from the prebuilt bundle. {detail}",
                reload_required = model_was_active,
            ) from exc
        logger.warning("llama update: failed", error = str(exc))
        raise _LlamaPhaseError(str(exc), reload_required = model_was_active) from exc
    except Exception as exc:
        logger.warning("llama update: failed", error = str(exc))
        if isinstance(exc, _LlamaPhaseError):
            raise
        if model_was_active:
            raise _LlamaPhaseError(str(exc), reload_required = True) from exc
        raise
    finally:
        mtmd_guard.close()
        # A kept non-GGUF slot stays loaded; its llama backend must not stay refused after the update.
        for llama in (backend, *marked):
            if llama is not None:
                try:
                    llama._llama_update_in_progress = False
                    if runtime_replaced:
                        llama._hip_graphs_off_dirs.clear()
                        llama._cuda_graphs_off = llama.cuda_hang_stopped = None
                        llama._ctx_checkpoints_off_keys.clear()
                except Exception:  # pragma: no cover - defensive
                    pass


def _block_mtmd_sidecar(stack: ExitStack) -> bool:
    """Not fail-closed: llama.cpp updates must work even where dictation cannot be imported."""
    try:
        from core.inference.stt_mtmd_sidecar import get_mtmd_stt_sidecar
        return stack.enter_context(get_mtmd_stt_sidecar().update_maintenance())
    except Exception as exc:  # noqa: BLE001 - the update proceeds without it
        logger.debug("llama update: mtmd coordination failed", error = str(exc))
        return False


def _block_prompt_upsampler(stack: ExitStack) -> bool:
    module = sys.modules.get("core.inference.flux3_prompt_upsampler")
    if module is None:
        return False
    try:
        return stack.enter_context(module.get_sidecar().update_maintenance())
    except Exception as exc:  # noqa: BLE001 - the update proceeds without it
        logger.debug("llama update: prompt upsampler coordination failed", error = str(exc))
        return False


_LLAMA_PHASE_WEIGHT = 0.7
_WHISPER_PHASE_WEIGHT = 0.3
_AUDIO_PHASE_WEIGHT = 0.3
_RELOAD_PHASE_WEIGHT = 0.1
_RELOAD_TIMEOUT_SECONDS = 1800

_reload_lock = threading.Lock()
_pending_reload = None
_reload_loop = None


def set_reload_loop(loop) -> None:
    global _reload_loop
    _reload_loop = loop


def _capture_reload_snapshot(backend):
    try:
        from core.inference import model_slots
        from core.inference.chat_media_swap import ChatSnapshot
        from core.inference.llama_keepwarm import launch_to_replay, loaded_identity

        if not getattr(backend, "is_loaded", False):
            return None
        if getattr(backend, "_native_grant_backed", False) or getattr(
            backend, "holds_no_vram", False
        ):
            return None
        if list(model_slots.slots):
            return None
        from core.inference import gpu_arbiter
        from utils.account_context import OWNER_ACCOUNT_ID

        # The restore runs as the owner; another account's model must not come back under it.
        holder = gpu_arbiter.owner_account(gpu_arbiter.CHAT)
        if holder is not None and holder != OWNER_ACCOUNT_ID:
            return None
        identity = loaded_identity()
        launch = launch_to_replay(backend)
        if identity is None or launch is None:
            return None
        return ChatSnapshot(
            identity = identity,
            launch = launch,
            model = getattr(backend, "model_identifier", None),
            context_length = getattr(backend, "_effective_context_length", None),
            extra = {"user_loaded": bool(getattr(backend, "_loaded_by_user_action", False))},
        )
    except Exception as exc:
        logger.debug("llama update: could not snapshot the loaded model", error = str(exc))
        return None


def _set_pending_reload(snap) -> None:
    global _pending_reload
    with _reload_lock:
        _pending_reload = snap


def _take_pending_reload():
    global _pending_reload
    with _reload_lock:
        snap, _pending_reload = _pending_reload, None
    return snap


def _reload_snapshot_model(snap) -> str:
    return getattr(snap, "model", None) or "your model"


def _reload_after_update(
    snap, still_running: Optional[Callable[[Future], None]] = None
) -> Optional[str]:
    """``still_running`` gets the reload when waiting for it timed out: it goes on loading."""
    loop = _reload_loop
    if loop is None or loop.is_closed():
        return "the server loop is unavailable"
    import asyncio

    from core.inference.chat_media_swap import StudioChat
    from utils.account_context import OWNER, arun_as

    async def _go():
        await StudioChat(OWNER.username).reload(snap, None)

    reload = None
    try:
        reload = asyncio.run_coroutine_threadsafe(arun_as(OWNER, _go()), loop)
        reload.result(timeout = _RELOAD_TIMEOUT_SECONDS)
    except Exception as exc:
        if still_running is not None and reload is not None and not reload.done():
            still_running(reload)
        return str(exc) or exc.__class__.__name__
    return None


def _run_reload_phase(set_progress) -> dict:
    snap = _take_pending_reload()
    if snap is None:
        return {"skipped": True, "skip_reason": "no_model"}
    set_progress(0.1)
    name = _reload_snapshot_model(snap)
    error = _reload_after_update(snap)
    if error is None:
        logger.info("llama update: model reloaded", model = name)
        return {
            "reload_required": True,
            "message": f"Reloaded {name} on the new build.",
        }
    logger.warning("llama update: automatic reload failed", model = name, error = error)
    return {
        "reload_required": True,
        "message": f"Could not restore {name} automatically ({error}). Reload your model to use it.",
    }


def _plan_llama_phase(backend_request: Optional[str] = None) -> dict:
    binary = _find_binary()
    if _studio_custom_path_active():
        return {
            "skip_reason": "custom_path",
            "refusal": {
                "started": False,
                "reason": "custom_path",
                "message": (
                    "llama.cpp is using the custom folder selected in Settings; "
                    "Unsloth won't replace it. Update that build yourself or restore "
                    "the bundled runtime first."
                ),
            },
        }
    # Installing into a --with-llama-cpp-dir link would write into the user's own checkout.
    if _active_install_is_local_link(binary):
        return {
            "skip_reason": "local_link",
            "refusal": {
                "started": False,
                "reason": "local_link",
                "message": (
                    "llama.cpp is a local directory linked with --with-llama-cpp-dir; "
                    "Unsloth won't replace it. Update your own llama.cpp checkout instead."
                ),
            },
        }
    marker = read_install_marker(binary)
    script = _installer_script()
    if script is None:
        return {
            "skip_reason": "installer_missing",
            "refusal": {
                "started": False,
                "reason": "installer_missing",
                "message": "install_llama_prebuilt.py could not be located.",
            },
        }

    if marker:
        # A direct POST or stale banner must not install when latest is not newer; force a fresh check.
        migration = False
        migration_target = None
        status = (
            {}
            if backend_request is not None
            else _llama_only_status(
                force_refresh = True,
                allow_source_probe_while_running = True,
            )
        )
        if backend_request is None and not status.get("update_available"):
            # Re-asking for "auto" keeps it automatic, so rocm_gfx and crash recovery survive.
            migration_target = _pending_backend_migration(binary, marker)
            if migration_target is None:
                return {
                    "skip_reason": "up_to_date",
                    "refusal": {
                        "started": False,
                        "reason": "up_to_date",
                        "message": (
                            "The installed Unsloth optimized llama.cpp build is already at the latest prebuilt."
                        ),
                    },
                }
            backend_request = "auto"
            migration = True
        install_dir = _install_dir_for(binary)
        repo = marker.get("published_repo") or DEFAULT_PUBLISHED_REPO
        from_tag = marker.get("tag") or marker.get("release_tag")
        asset = marker.get("asset")
        llama_backend = marker.get("llama_backend")
        # Must match the migration offer's rocm_gfx recovery, or the apply refuses it as already_selected.
        rocm_gfx = _remembered_rocm_gfx(marker)
        # Backend switch pins the installed release (whisper needs it), else the offered one (#6219); macOS unpinned.
        installed_release_tag = marker.get("release_tag") or marker.get("tag")
        wanted_tag = (
            installed_release_tag if backend_request is not None else status.get("latest_tag")
        )
        withdrawn = bool(status.get("withdrawn"))
        if backend_request is None and (withdrawn or not latest_is_confirmed(repo)):
            # Going back, or with a cached latest, installs only the build github.com names; an API answer alone cannot push one.
            confirmed = _freshness_flow.latest_pointer_tag(repo)
            if not withdrawn and is_behind(installed_release_tag, confirmed):
                wanted_tag = confirmed
            if confirmed != wanted_tag:
                return {
                    "skip_reason": "latest_unconfirmed",
                    "refusal": {
                        "started": False,
                        "reason": "latest_unconfirmed",
                        "message": (
                            f"GitHub did not confirm {wanted_tag} as the latest release, so the "
                            "installed Unsloth optimized llama.cpp was kept. Try again later."
                        ),
                    },
                }
        pin_release_tag = None if sys.platform == "darwin" else wanted_tag
    elif backend_request is not None:
        return {
            "skip_reason": "not_prebuilt",
            "refusal": {
                "started": False,
                "reason": "not_prebuilt",
                "message": (
                    "This llama.cpp install was not made from an Unsloth prebuilt, so "
                    "its backend cannot be switched from here."
                ),
            },
        }
    else:
        # Apply the detection checks so a direct POST cannot downgrade a newer source build.
        src = _source_build_status(binary, force_refresh = True) if binary else None
        if src is None:
            return {
                "skip_reason": "no_prebuilt_available",
                "refusal": {
                    "started": False,
                    "reason": "no_prebuilt_available",
                    "message": (
                        "No official llama.cpp prebuilt is available for this host, "
                        "so the source build cannot be swapped automatically."
                    ),
                },
            }
        if not src.get("update_available"):
            return {
                "skip_reason": "up_to_date",
                "refusal": {
                    "started": False,
                    "reason": "up_to_date",
                    "message": (
                        "The installed llama.cpp build is already at or newer than the "
                        "latest prebuilt."
                    ),
                },
            }
        res = _resolve_prebuilt_for_host()
        install_dir = _llama_install_root(binary)
        repo = (res or {}).get("repo") or DEFAULT_PUBLISHED_REPO
        from_tag = None
        asset = (res or {}).get("asset")
        llama_backend = None
        rocm_gfx = None
        # No pin: source-build detection and the unpinned apply use the same resolver.
        pin_release_tag = None
        withdrawn = False
        migration = False
        migration_target = None

    if install_dir is None:
        return {
            "skip_reason": "no_install_dir",
            "refusal": {
                "started": False,
                "reason": "no_install_dir",
                "message": "Could not determine the Unsloth optimized llama.cpp install directory.",
            },
        }
    return {
        "spec": {
            "install_dir": install_dir,
            "repo": repo,
            "asset": asset,
            "script": script,
            "pin_release_tag": pin_release_tag,
            "from_tag": from_tag,
            "llama_backend": llama_backend,
            "rocm_gfx": rocm_gfx,
            "backend_request": backend_request,
            # Lets the caller present this as an update, not a switch.
            "migration": migration,
            "migration_target": migration_target,
            "withdrawn": withdrawn,
        }
    }


def start_update() -> dict:
    """Starts or returns the in-flight background update of llama.cpp, whisper.cpp and audio.cpp."""
    if update_checks_disabled():
        with _job_lock:
            job = dict(_job)
        return {
            "started": False,
            "reason": "update_checks_disabled",
            "message": (
                "Update checks are disabled (UNSLOTH_DISABLE_UPDATE_CHECK=1). "
                "Unset it and restart Unsloth to update Unsloth optimized llama.cpp from here."
            ),
            "job": job,
        }
    return _start_llama_job()


def start_backend_switch(backend: str) -> dict:
    """Shares the update's job and lock so a switch and an update never race; poll get_update_status()."""
    normalized = normalize_backend(backend)
    if normalized is None or normalized not in REQUESTABLE_BACKENDS:
        with _job_lock:
            job = dict(_job)
        return {
            "started": False,
            "reason": "unknown_backend",
            "message": f"{backend!r} is not a llama.cpp backend Unsloth can install.",
            "job": job,
        }
    env_backend = _env_backend_override()
    if env_backend is not None:
        with _job_lock:
            job = dict(_job)
        return {
            "started": False,
            "reason": "environment_override",
            "message": (
                f"Unsloth optimized llama.cpp is controlled by the {env_backend} environment override. "
                "Unset it and restart Unsloth before switching backends here."
            ),
            "job": job,
        }

    return _start_llama_job(backend_request = normalized)


def _update_can_move_the_backend(llama_will_run: bool) -> bool:
    if not llama_will_run:
        return False
    return marker_backend_request(read_install_marker(_find_binary())) == "auto"


def _repair_pairing_plan_or_empty(llama_will_run: bool, llama_skip_reason: Optional[str]) -> dict:
    try:
        from utils import whisper_cpp_update
        if not llama_will_run:
            if llama_skip_reason != "already_selected":
                return {}
            if not whisper_cpp_update.slim_pairing_is_stale():
                return {}
        return whisper_cpp_update.repair_pairing_plan()
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug("llama switch: whisper repair probe failed", error = str(exc))
        return {}


def _whisper_phase_plan(
    backend_request: Optional[str],
    *,
    llama_will_run: bool,
    llama_skip_reason: Optional[str] = None,
    migration: bool = False,
    llama_goes_back: bool = False,
) -> dict:
    """A switch installing nothing needs no whisper re-pair, unless a failed earlier re-pair left the pairing stale."""
    if llama_goes_back:
        try:
            from utils import whisper_cpp_update
            follow = whisper_cpp_update.follow_llama_plan()
        except Exception as exc:  # pragma: no cover - defensive
            logger.debug("llama update: whisper follow probe failed", error = str(exc))
            return {}
        if follow.get("skip_reason") not in ("not_installed", "self_contained"):
            return follow
    # A migration needs whisper's chained plan; the repair-only branch drops updates.
    if backend_request is None or migration:
        chained = (
            _whisper_chain_status(force_refresh = True, paired_llama_will_update = llama_will_run) or {}
        )
        if chained.get("phase") is not None:
            return chained
        if backend_request is None:
            if not _update_can_move_the_backend(llama_will_run):
                return chained
            repair = _repair_pairing_plan_or_empty(llama_will_run, llama_skip_reason)
            return repair if repair.get("phase") is not None else chained
    return _repair_pairing_plan_or_empty(llama_will_run, llama_skip_reason)


def _claim_operation(backend_request: Optional[str]) -> bool:
    with _job_lock:
        if not _operation_lock.acquire(blocking = False):
            return False
        if _job["state"] == _JOB_RUNNING:
            _operation_lock.release()
            return False
        _job.update(_flow.new_job())
        _job.update(
            state = _JOB_RUNNING,
            operation = "switch" if backend_request is not None else "update",
            requested_backend = backend_request,
            message = (
                f"Checking the {backend_request} Unsloth optimized llama.cpp build..."
                if backend_request is not None
                else "Checking for Unsloth optimized llama.cpp updates..."
            ),
            progress = 0.0,
            started_at = _utcnow(),
        )
    return True


def _finish_planning_refusal(reason: str, message: str) -> dict:
    succeeded = reason in {"up_to_date", "already_selected"}
    with _job_lock:
        _job.update(
            state = _JOB_SUCCESS if succeeded else _JOB_ERROR,
            message = message,
            error = None if succeeded else message,
            progress = 1.0 if succeeded else None,
            finished_at = _utcnow(),
        )
        job = dict(_job)
    return {"started": False, "reason": reason, "message": message, "job": job}


def _restore_model_after_failed_job() -> Optional[str]:
    snap = _take_pending_reload()
    if snap is None:
        return None
    name = _reload_snapshot_model(snap)
    error = _reload_after_update(snap)
    if error is None:
        logger.info("llama update: model reloaded after a failed update", model = name)
        return f"Reloaded {name}."
    logger.warning("llama update: automatic reload failed", model = name, error = error)
    return f"Could not restore {name} automatically. Reload your model to use it."


def _run_claimed_job(phases: list[dict], release_chat: Callable[[], None]) -> None:
    try:
        _flow.run_chained_update(
            phases, job = _job, job_lock = _job_lock, on_failure = _restore_model_after_failed_job
        )
    except Exception as exc:  # pragma: no cover - phase failures are handled inside the runner
        logger.exception("llama update: job runner failed", error = str(exc))
        with _job_lock:
            _job.update(
                state = _JOB_ERROR,
                message = "Unsloth optimized llama.cpp install failed.",
                error = str(exc),
                finished_at = _utcnow(),
            )
    finally:
        _operation_lock.release()
        release_chat()
        # The projector precision follows the installed backend.
        with suppress(Exception):
            from utils.models.model_config import device_mmproj_precision
            device_mmproj_precision.cache_clear()


def _start_llama_job(backend_request: Optional[str] = None) -> dict:
    # The install unloads the chat model, so a sweep refuses it and none starts until it ends.
    from routes.benchmarks import admit_chat_eviction

    try:
        release_chat = admit_chat_eviction()
    except RuntimeError as exc:
        with _job_lock:
            job = dict(_job)
        return {
            "started": False,
            "reason": "benchmark_running",
            "message": str(exc),
            "job": job,
        }
    handed_to_worker = False
    try:
        result = _start_admitted_llama_job(backend_request, release_chat)
        handed_to_worker = result["started"]
        return result
    finally:
        if not handed_to_worker:
            release_chat()


def _start_admitted_llama_job(
    backend_request: Optional[str], release_chat: Callable[[], None]
) -> dict:
    # Read before the claim replaces the previous job.
    whisper_retry = _whisper_retry_owed()
    if not _claim_operation(backend_request):
        with _job_lock:
            return {
                "started": False,
                "reason": "already_running",
                "message": _ALREADY_RUNNING_MESSAGE,
                "job": dict(_job),
            }

    handed_to_worker = False
    migration = False
    try:
        # Claim before planning so no second job can change the install under this plan.
        llama_plan = _plan_llama_phase(backend_request)
        llama_spec = llama_plan.get("spec")
        if llama_spec is not None and llama_spec.get("migration"):
            # Adopt the migration's "auto" request, but keep the claimed operation an "update".
            migration = True
            backend_request = llama_spec["backend_request"]
            with _job_lock:
                _job.update(requested_backend = backend_request)
        if backend_request is not None and llama_spec is not None:
            resolved = _resolve_backends_for_host(
                llama_spec["install_dir"],
                force_refresh = True,
                published_repo = llama_spec["repo"],
                # Without this replay "auto" re-resolves to CPU and the migration is refused.
                rocm_gfx = llama_spec.get("rocm_gfx"),
            )
            if not resolved:
                return _finish_planning_refusal(
                    "unresolved",
                    "Could not verify the available Unsloth optimized llama.cpp backends. Try again online.",
                )
            options = _backend_options(resolved)
            option = next((o for o in options if o["backend"] == backend_request), None)
            if (
                option is None
                or not option["available"]
                or (backend_request != "auto" and option["resolved_backend"] != backend_request)
            ):
                return _finish_planning_refusal(
                    "backend_unavailable",
                    f"No {backend_request} Unsloth optimized llama.cpp build is available for this machine.",
                )
            marker = read_install_marker(_find_binary())
            if marker_backend_request(marker) == backend_request and _selection_applied(
                backend_request, marker_backend(marker), options
            ):
                llama_plan = {
                    "skip_reason": "already_selected",
                    "refusal": {
                        "started": False,
                        "reason": "already_selected",
                        "message": (
                            f"Unsloth optimized llama.cpp is already set to {backend_request}."
                        ),
                    },
                }
                llama_spec = None

        whisper_plan = _whisper_phase_plan(
            backend_request,
            llama_will_run = llama_spec is not None,
            llama_skip_reason = llama_plan.get("skip_reason"),
            migration = migration,
            llama_goes_back = bool((llama_spec or {}).get("withdrawn")),
        )
        whisper_spec = (whisper_plan or {}).get("phase")
        # audio.cpp ships its own ggml, so a backend switch never touches it.
        audio_plan = (
            (_audio_chain_status(force_refresh = True) or {})
            if backend_request is None or migration
            else {}
        )
        audio_spec = audio_plan.get("phase")
        if (
            backend_request is None
            and llama_spec is None
            and audio_spec is None
            and whisper_spec is not None
            and not whisper_spec.get("repair")
            and not whisper_spec.get("withdrawn")
            and not whisper_retry
        ):
            # whisper.cpp never runs an update job by itself, except to retry.
            whisper_spec = None
        if llama_spec is None and whisper_spec is None and audio_spec is None:
            refusal = llama_plan["refusal"]
            return _finish_planning_refusal(refusal["reason"], refusal["message"])

        whisper_run = None
        if whisper_spec is not None:
            from utils import whisper_cpp_update as _whisper
            whisper_run = (
                (lambda set_progress: _whisper.run_repair_phase(whisper_spec, set_progress))
                if whisper_spec.get("repair")
                else (
                    lambda set_progress: _whisper.run_first_install_phase(
                        whisper_spec, set_progress
                    )
                )
                if whisper_spec.get("first_install")
                else (
                    lambda set_progress: _whisper.run_chained_phase_after_llama(
                        whisper_spec, set_progress
                    )
                )
                if llama_spec is not None
                else (lambda set_progress: _whisper.run_chained_phase(whisper_spec, set_progress))
            )

        audio_run = None
        if audio_spec is not None:
            from utils import audio_cpp_update as _audio
            audio_run = lambda set_progress: _audio.run_chained_phase(audio_spec, set_progress)

        phases = [
            {
                "name": "llama",
                "weight": _LLAMA_PHASE_WEIGHT,
                "failure_message": (
                    f"Could not switch Unsloth optimized llama.cpp to {backend_request}."
                    if backend_request is not None and not migration
                    else "Unsloth optimized llama.cpp update failed."
                ),
                "skip_reason": llama_plan.get("skip_reason"),
                "run": (
                    (
                        lambda set_progress: _run_llama_phase(
                            llama_spec["install_dir"],
                            llama_spec["repo"],
                            llama_spec["asset"],
                            llama_spec["script"],
                            llama_spec["pin_release_tag"],
                            set_progress,
                            llama_backend = llama_spec.get("llama_backend"),
                            rocm_gfx = llama_spec.get("rocm_gfx"),
                            backend_request = llama_spec.get("backend_request"),
                            migration_target = llama_spec.get("migration_target"),
                            withdrawn = bool(llama_spec.get("withdrawn")),
                        )
                    )
                    if llama_spec
                    else None
                ),
            },
            {
                "name": "whisper",
                "weight": _WHISPER_PHASE_WEIGHT,
                "failure_message": (
                    "whisper.cpp could not be re-paired with the new backend."
                    if backend_request is not None
                    else "whisper.cpp update failed."
                ),
                # The whisper sidecar reload must not trip the job-level reload flag the chat frontend resyncs on.
                "affects_job_reload": False,
                "skip_reason": (whisper_plan or {}).get("skip_reason") or "unavailable",
                "run": whisper_run,
            },
            {
                "name": "audio",
                "weight": _AUDIO_PHASE_WEIGHT,
                "failure_message": "audio.cpp update failed.",
                "affects_job_reload": True,
                "reports_job_tag": False,
                "skip_reason": audio_plan.get("skip_reason") or "unavailable",
                "run": audio_run,
            },
            {
                "name": "reload",
                "weight": _RELOAD_PHASE_WEIGHT,
                "failure_message": "Could not reload the model.",
                "skip_reason": "no_model",
                "run": _run_reload_phase if llama_spec is not None else None,
            },
        ]
        running = " + ".join(
            name
            for name, spec in (
                ("llama.cpp", llama_spec),
                ("whisper.cpp", whisper_spec),
                ("audio.cpp", audio_spec),
            )
            if spec
        )
        if backend_request is not None and llama_spec is not None:
            starting_message = (
                f"Installing the {backend_request} Unsloth optimized llama.cpp build..."
            )
        elif backend_request is not None:
            starting_message = "Re-pairing whisper.cpp with Unsloth optimized llama.cpp..."
        else:
            starting_message = f"Downloading and installing the latest {running} prebuilt..."

        with _job_lock:
            _job.update(
                message = starting_message,
                from_tag = (llama_spec or {}).get("from_tag"),
            )
            job_snapshot = dict(_job)

        thread = threading.Thread(
            target = _run_claimed_job,
            args = (phases, release_chat),
            name = "llama-cpp-backend-switch" if backend_request else "llama-cpp-update",
            daemon = True,
        )
        try:
            thread.start()
        except Exception as exc:  # pragma: no cover - interpreter resource failure
            with _job_lock:
                _job.update(
                    state = _JOB_ERROR,
                    message = "Could not start the Unsloth optimized llama.cpp install worker.",
                    error = str(exc),
                    finished_at = _utcnow(),
                )
                failed_job = dict(_job)
            return {
                "started": False,
                "reason": "worker_start_failed",
                "message": "Could not start the Unsloth optimized llama.cpp install worker.",
                "job": failed_job,
            }
        handed_to_worker = True
        return {"started": True, "reason": None, "job": job_snapshot}
    except Exception as exc:
        with _job_lock:
            _job.update(
                state = _JOB_ERROR,
                message = "Could not plan the Unsloth optimized llama.cpp install.",
                error = str(exc),
                finished_at = _utcnow(),
            )
        raise
    finally:
        if not handed_to_worker:
            _operation_lock.release()


def _reset_job_for_tests() -> None:
    _flow.reset_job(_job, _job_lock)
