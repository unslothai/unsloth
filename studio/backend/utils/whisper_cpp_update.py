# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""In-app whisper.cpp prebuilt update: the *apply* half over utils.whisper_cpp_freshness, running install_whisper_prebuilt.py to download the newest bundle for this host and atomically swap it in. Applies only run as the whisper phase of the combined llama+whisper update (utils.llama_cpp_update.start_update chains run_chained_phase); there is no standalone whisper update trigger. Detection is delegated to check_prebuilt_freshness(), and ``update_available`` (installed_tag != latest_tag) is laxer than freshness' ``stale`` (which also requires the install to be >= 3 days old); the UI shows the single main update item on update_available. Everything fails open: a missing marker, offline GitHub or a source build reports update_available=False and never blocks the app. The mechanics (managed-root resolution, local-link detection, the resolve probe, the streamed installer run) live in utils.prebuilt.update_flow; this module keeps the whisper policy, and the ``job`` dict in the status payload stays idle (kept for response-shape stability) since chained applies report progress through the llama job."""

from __future__ import annotations

import os
import platform
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Optional

import structlog

from utils.prebuilt import update_flow as _flow
from utils.prebuilt.freshness_flow import is_withdrawn
from utils.prebuilt.whisper_layout import canonical_install_root
from utils.update_status import update_checks_disabled
from utils.whisper_cpp_freshness import (
    _INSTALL_MARKER_NAME,
    PIN_VARS,
    check_prebuilt_freshness,
    is_behind,
    latest_published_release,
    latest_release_assets,
    parse_release_version,
    read_install_marker,
    reset_caches,
    sizes_known,
    update_download_size_bytes,
)

logger = structlog.get_logger(__name__)

DEFAULT_PUBLISHED_REPO = "unslothai/whisper.cpp"
_INSTALL_TIMEOUT_SECONDS = 1800

# Always-idle job payload: whisper applies run inside the chained llama job, so nothing flips this to running. Kept so status payload shapes stay stable.
_job_lock = threading.Lock()
_job: dict = _flow.new_job()

_rocm_install_args = _flow.rocm_install_args

# setup.sh / setup.ps1 skip a managed whisper.cpp when these are set, so an update does too.
_SETUP_SKIP_VARS = ("WHISPER_SERVER_PATH", "UNSLOTH_WHISPER_CPP_PATH")
# Studio-home record ("installed" or setup's "skipped"): if present, a missing whisper.cpp is missing on purpose.
_CHOICE_RECORD_NAME = ".whisper-cpp-choice"


def _find_binary() -> Optional[str]:
    """Locate the active whisper-server binary via the STT sidecar's own resolver so update targets exactly what Unsloth runs. Lazy import keeps the heavy inference module off this module's import path."""
    try:
        from core.inference.stt_ggml_sidecar import find_whisper_server_binary
        return find_whisper_server_binary()
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug("whisper update: binary discovery failed", error = str(exc))
        return None


def _install_dir_for(binary_path: Optional[str]) -> Optional[Path]:
    """The directory holding UNSLOTH_WHISPER_PREBUILT_INFO.json: the install root install_whisper_prebuilt.py wrote (``<install-dir>`` whose canonical server is ``build/bin/whisper-server``) and the one we re-install into."""
    root = canonical_install_root(binary_path)
    if root is not None and (root / _INSTALL_MARKER_NAME).is_file():
        return root
    return _flow.install_dir_for(binary_path, marker_name = _INSTALL_MARKER_NAME)


def _installer_script() -> Optional[Path]:
    """Locate install_whisper_prebuilt.py (UNSLOTH_WHISPER_INSTALLER wins)."""
    return _flow.find_installer_script(
        env_var = "UNSLOTH_WHISPER_INSTALLER", script_name = "install_whisper_prebuilt.py"
    )


# Markerless (source-build) installs have no UNSLOTH_WHISPER_PREBUILT_INFO.json, so we ask the installer whether an official prebuilt now exists for this host.
_resolve_memo: dict = {}
_pinned_resolve_memo: dict = {}


def _resolve_prebuilt_for_host(
    *,
    force_refresh: bool = False,
    backend: Optional[str] = None,
    published_repo: Optional[str] = None,
    published_release_tag: Optional[str] = None,
) -> Optional[dict]:
    """Run install_whisper_prebuilt.py --resolve-prebuilt (no download); return {prebuilt_available, repo, release_tag, upstream_tag, backend, asset, os, arch, ...} or None. Fail-open: any error -> None so a source build never blocks the app. A caller installing a pinned release must pass the same pin here, or it probes a different artifact than it installs: the unpinned latest pointer sorts by commit date and can lag the published_at pick (#6219)."""
    extra_args = ("--backend", backend) if backend else ()
    if published_repo:
        extra_args += ("--published-repo", published_repo)
    if published_release_tag:
        extra_args += ("--published-release-tag", published_release_tag)
    return _flow.resolve_prebuilt_for_host(
        force_refresh = force_refresh,
        memo = _pinned_resolve_memo if published_release_tag else _resolve_memo,
        installer_script = lambda: _installer_script(),
        log_message = "whisper update: resolve-prebuilt failed",
        extra_args = extra_args,
    )


def _version_output(binary: str) -> Optional[str]:
    try:
        proc = subprocess.run(
            [binary, "--version"],
            capture_output = True,
            text = True,
            encoding = "utf-8",
            errors = "replace",
            timeout = 20,
        )
    except Exception:  # pragma: no cover - defensive
        return None
    if proc.returncode != 0:
        return None  # a failed run is retried, never kept
    return (proc.stderr or "") + (proc.stdout or "")


def _installed_whisper_version(binary: Optional[str]) -> Optional[str]:
    """Best-effort ``v<A.B.C>`` from ``whisper-server --version``. None when the binary is missing, reports no version, or cannot run. Used only for the markerless source-build downgrade guard, so it fails open to None."""
    if not binary:
        return None
    from utils import binary_scan

    # Once per binary version: an update or replace changes the key and re-runs it.
    output = binary_scan.probe(
        binary, "whisper_server_version", lambda: _version_output(binary), keep = bool
    )
    m = re.search(r"v?(\d+\.\d+\.\d+)", output or "")
    if not m:
        return None
    return f"v{m.group(1)}"


def _whisper_install_root(binary: Optional[str]) -> Optional[Path]:
    """The Unsloth-managed whisper.cpp root the active binary lives under, or None when the binary is unmanaged (see update_flow.managed_install_root)."""
    return _flow.managed_install_root(
        binary,
        marker_root = _install_dir_for(binary),
        server_path_var = "WHISPER_SERVER_PATH",
        cpp_path_var = "UNSLOTH_WHISPER_CPP_PATH",
        dir_name = "whisper.cpp",
    )


def _source_build_status(binary: str, *, force_refresh: bool) -> Optional[dict]:
    """Update status for a markerless (source-build) install: offer the official prebuilt when one exists for this host and is newer than the installed binary. None -> caller falls through to the no-marker default (unsupported)."""
    res = _resolve_prebuilt_for_host(force_refresh = force_refresh)
    if not res or not res.get("prebuilt_available"):
        return None
    release_tag = res.get("release_tag")
    if not release_tag:
        return None
    # No resolvable install root (e.g. a pinned WHISPER_SERVER_PATH we cannot manage) means an apply would not take effect, so do not offer it.
    if _whisper_install_root(binary) is None:
        return None
    installed_tag = _installed_whisper_version(binary)
    installed_key = parse_release_version(installed_tag) if installed_tag else None
    latest_key = parse_release_version(release_tag)
    if installed_key is None or latest_key is None:
        # Unknown installed/latest version (involuntary source-build case): treat as behind so we still offer the prebuilt.
        update_available = True
    else:
        # Same downgrade guard as is_behind: only a strictly newer key is behind.
        update_available = latest_key > installed_key
    latest = release_tag
    # Size of the resolved prebuilt, so source builds show it like the marker path. Fails open to None (offline / asset absent from release).
    update_size_bytes = None
    if update_available:
        asset_name = res.get("asset")
        if isinstance(asset_name, str) and asset_name:
            try:
                assets = latest_release_assets(res.get("repo"), force_refresh = force_refresh)
                if assets:
                    update_size_bytes = assets.get(asset_name)
            except Exception as exc:  # pragma: no cover - network defensive
                logger.debug("whisper update: source-build size lookup failed", error = str(exc))
    with _job_lock:
        job = dict(_job)
    return {
        "supported": True,
        "update_available": update_available,
        "stale": False,
        "installed_tag": installed_tag,
        "latest_tag": latest,
        "published_repo": res.get("repo"),
        "installed_at_utc": None,
        "age_days": None,
        "source_build": True,
        "update_size_bytes": update_size_bytes,
        "job": job,
    }


def _active_install_is_local_link(binary: Optional[str]) -> bool:
    """True when the active whisper-server resolves through a locally-linked whisper.cpp directory (see update_flow.active_install_is_local_link)."""
    return _flow.active_install_is_local_link(binary, dir_name = "whisper.cpp")


def _local_link_status() -> dict:
    """Status payload for a local-link install: unmanaged, no update offered."""
    return _flow.local_link_status(_job, _job_lock)


def _paired_release_withdrawn(marker: Optional[dict]) -> bool:
    """A slim install still linked to a withdrawn llama.cpp that llama.cpp itself has left: its half of the way back failed."""
    from utils.llama_cpp_update import _find_binary as find_llama
    from utils.llama_cpp_freshness import read_install_marker as read_llama_marker

    llama = read_llama_marker(find_llama()) or {}
    return is_withdrawn(
        {**(marker or {}), "published_repo": llama.get("published_repo")},
        (marker or {}).get("paired_llama_tag"),
        llama.get("release_tag"),
        pin_vars = PIN_VARS,
    )


def get_update_status(*, force_refresh: bool = False) -> dict:
    """Report whether a newer prebuilt exists plus the current job state. force_refresh bypasses the 24h release cache for an explicit "check now"."""
    binary = _find_binary()
    # A locally-linked whisper.cpp dir is the user's own tree; never offer to replace it. Bail before any network/freshness work.
    if _active_install_is_local_link(binary):
        return _local_link_status()
    marker = read_install_marker(binary)
    checks_disabled = update_checks_disabled()

    # No marker = source build / custom path. Offer the official prebuilt if one exists for this host.
    if marker is None and binary is not None and not checks_disabled:
        src = _source_build_status(binary, force_refresh = force_refresh)
        if src is not None:
            return src

    repo = (marker or {}).get("published_repo") or DEFAULT_PUBLISHED_REPO

    if force_refresh and repo and not checks_disabled:
        try:
            latest_published_release(repo, force_refresh = True)
        except Exception as exc:  # pragma: no cover - network defensive
            logger.debug("whisper update: force refresh failed", error = str(exc))

    freshness = check_prebuilt_freshness(binary)
    installed = freshness.get("installed_tag")
    latest = freshness.get("latest_tag")
    compatible_override = False
    if sys.platform == "darwin" and marker is not None and not checks_disabled:
        resolved = _resolve_prebuilt_for_host(
            force_refresh = force_refresh,
            backend = marker.get("backend") if isinstance(marker.get("backend"), str) else None,
        )
        compatible_latest = (resolved or {}).get("release_tag")
        if (resolved or {}).get("prebuilt_available") and isinstance(compatible_latest, str):
            compatible_override = compatible_latest != latest
            latest = compatible_latest
    withdrawn = bool(freshness.get("withdrawn")) or bool(
        latest and not is_behind(installed, latest) and _paired_release_withdrawn(marker)
    )
    # `behind` compares the release version with a downgrade guard, so a lagging /releases/latest or lower published tag can't show a false update (whisper_cpp_freshness.is_behind).
    update_available = bool(
        freshness.get("has_marker")
        and (
            withdrawn
            or (
                is_behind(installed, latest)
                if sys.platform == "darwin" and marker is not None
                else freshness.get("behind")
            )
        )
    )

    # Size of the prebuilt Update would download, for the banner. Only when an update is offered; fails open to None (offline / no matching asset).
    update_size_bytes = None
    if (
        update_available
        and not compatible_override
        and (not withdrawn or force_refresh or sizes_known(repo))
    ):
        try:
            update_size_bytes = update_download_size_bytes(
                marker,
                latest,
                freshness.get("published_repo") or repo,
                force_refresh = force_refresh,
            )
        except Exception as exc:  # pragma: no cover - network defensive
            logger.debug("whisper update: size lookup failed", error = str(exc))

    with _job_lock:
        job = dict(_job)

    return {
        "supported": bool(freshness.get("has_marker")),
        "update_available": update_available,
        "withdrawn": withdrawn,
        "stale": bool(update_available and freshness.get("stale")),
        "installed_tag": installed,
        "latest_tag": latest,
        "published_repo": freshness.get("published_repo") or repo,
        "installed_at_utc": freshness.get("installed_at_utc"),
        "age_days": freshness.get("age_days"),
        "source_build": False,
        "update_size_bytes": update_size_bytes,
        "job": job,
    }


def _install_latest(
    install_dir: Path,
    repo: str,
    asset: Optional[str],
    backend: Optional[str],
    script: Path,
    set_progress,
    pin_release_tag: Optional[str] = None,
) -> dict:
    """Replace whisper.cpp while the sidecar blocks every new load."""
    try:
        from core.inference.stt_ggml_sidecar import get_ggml_stt_sidecar
        sidecar = get_ggml_stt_sidecar()
    except Exception as exc:
        # Replacing the tree without the singleton's maintenance barrier would reopen the Windows executable-lock and stale-process races. Fail closed.
        raise RuntimeError("could not coordinate the whisper.cpp sidecar update") from exc

    # update_maintenance publishes its guard before waiting for an existing transcription, unloads the warm server, and holds the sidecar lock across the complete atomic install. No new process can relock or outlive the tree.
    with sidecar.update_maintenance() as model_was_active:
        return _install_latest_while_blocked(
            install_dir,
            repo,
            asset,
            backend,
            script,
            set_progress,
            pin_release_tag = pin_release_tag,
            model_was_active = model_was_active,
        )


def _install_latest_while_blocked(
    install_dir: Path,
    repo: str,
    asset: Optional[str],
    backend: Optional[str],
    script: Path,
    set_progress,
    *,
    pin_release_tag: Optional[str],
    model_was_active: bool,
) -> dict:
    """Run the installer with the sidecar already in update maintenance."""

    cmd = [
        sys.executable,
        str(script),
        "--install-dir",
        str(install_dir),
        "--whisper-tag",
        "latest",
        "--published-repo",
        repo,
    ]
    if isinstance(backend, str) and backend:
        cmd.extend(["--backend", backend])
    if pin_release_tag:
        cmd.extend(["--published-release-tag", pin_release_tag])
    cmd.extend(_rocm_install_args(asset))
    logger.info("whisper update: installing", cmd = " ".join(cmd))
    env = dict(os.environ, UNSLOTH_PROGRESS_PERCENT_STEP = "5")
    _flow.stream_installer(
        cmd,
        env,
        set_progress = set_progress,
        timeout_seconds = _INSTALL_TIMEOUT_SECONDS,
    )

    # Drop stale caches so the banner re-checks the swapped marker. If GitHub is offline, latest stays unknown and the banner fails open.
    reset_caches(drop_disk = True)
    try:
        latest_published_release(repo, force_refresh = True)
    except Exception as exc:  # pragma: no cover - network defensive
        logger.debug("whisper update: post-install freshness refresh failed", error = str(exc))
    new_marker = read_install_marker(_find_binary())
    new_tag = (new_marker or {}).get("release_tag")
    logger.info("whisper update: success", to_tag = new_tag)
    return {
        "to_tag": new_tag,
        "reload_required": model_was_active,
        "message": (
            f"Updated whisper.cpp to {new_tag}."
            + (" Reload your model to use it." if model_was_active else "")
        ),
    }


def _installed_llama_bundle() -> tuple[Optional[str], Optional[str]]:
    """Backend and asset name of the managed llama.cpp runtime a slim install rides."""
    try:
        from utils.llama_cpp_freshness import read_install_marker as read_llama_marker
        from utils.llama_cpp_update import _find_binary as find_llama_binary
        from utils.prebuilt.llama_backend import marker_backend

        marker = read_llama_marker(find_llama_binary()) or {}
        backend = marker_backend(marker)
        # No whisper SYCL build: the cpu slim bundle hardlinks every libggml*, libggml-sycl included.
        return ("cpu" if backend == "sycl" else backend), marker.get("asset")
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug("whisper repair: llama pairing lookup failed", error = str(exc))
        return None, None


def slim_pairing_is_stale() -> bool:
    """Whether a slim install still hardlinks the runtime of a different backend. The same comparison ``run_repair_phase`` makes before it does any work, exposed so the llama planner can tell a re-pair that is still owed from one already done: a repair that failed retryably leaves exactly this state, llama has moved, whisper has not."""
    backend, _ = _installed_llama_bundle()
    if backend is None:
        return False
    marker = read_install_marker(_find_binary())
    if not marker or marker.get("install_kind") != "slim":
        return False
    return marker.get("backend") != backend


def repair_pairing_plan() -> dict:
    """Whisper's half of a llama.cpp backend switch. A slim install has no ggml of its own (it hardlinks llama's) so replacing the llama bundle leaves dictation on the very backend the switch was meant to leave behind. Only whether such an install exists is decided here: which backend to install is whatever the llama phase actually lands on, which the runner reads from the marker once that phase has finished."""
    plan: dict = {"update_available": False, "skip_reason": None, "phase": None}
    binary = _find_binary()
    if _active_install_is_local_link(binary):
        plan["skip_reason"] = "local_link"
        return plan
    marker = read_install_marker(binary)
    if marker is None:
        plan["skip_reason"] = "source_build" if binary else "not_installed"
        return plan
    if marker.get("install_kind") != "slim":
        # Carries its own ggml, so llama's backend is not its backend.
        plan["skip_reason"] = "self_contained"
        return plan
    script = _installer_script()
    if script is None:
        plan["skip_reason"] = "installer_missing"
        return plan
    install_dir = _install_dir_for(binary)
    if install_dir is None:
        plan["skip_reason"] = "no_install_dir"
        return plan
    plan["update_available"] = True
    plan["phase"] = {
        "install_dir": install_dir,
        "repo": marker.get("published_repo") or DEFAULT_PUBLISHED_REPO,
        "script": script,
        # Unpinned: the installer resolves the whisper release that pairs with whichever llama.cpp release is installed when this phase runs.
        "pin_release_tag": None,
        "repair": True,
    }
    return plan


def follow_llama_plan() -> dict:
    if (read_install_marker(_find_binary()) or {}).get("release_pinned") or any(
        (os.environ.get(name) or "").strip() for name in PIN_VARS
    ):
        return {"update_available": False, "skip_reason": "pinned", "phase": None}
    plan = repair_pairing_plan()
    if plan["phase"] is not None:
        plan["phase"]["follow_llama"] = True
    return plan


def run_repair_phase(phase: dict, set_progress) -> dict:
    """Reinstall the slim whisper bundle for the backend llama.cpp now runs."""
    backend, llama_asset = _installed_llama_bundle()
    if backend is None:
        logger.info("whisper repair: skipped, llama backend unknown")
        return {}
    before = read_install_marker(_find_binary()) or {}
    follow = bool(phase.get("follow_llama"))
    if before.get("backend") == backend and not follow:
        # Detection can land back on the backend whisper is already built against, and the switch preserves the release, so the hardlinks still point at the same build. Nothing to repair, and nothing to claim was repaired.
        return {}
    try:
        result = _install_latest(
            phase["install_dir"],
            phase["repo"],
            # The llama asset names the AMD arch the new bundle was built for.
            llama_asset,
            backend,
            phase["script"],
            set_progress,
            pin_release_tag = phase.get("pin_release_tag"),
        )
    except _flow.InstallerExit as exc:
        if exc.returncode != 2:
            raise
        # 2 is "no compatible release": this llama.cpp release publishes no whisper bundle for the new backend. The old hardlinked runtime still works, so dictation degrades rather than failing the switch.
        logger.info("whisper repair: skipped", backend = backend, detail = str(exc)[-500:])
        if follow:
            return {"skipped": True, "skip_reason": "paired_llama_unavailable"}
        return {
            "message": (
                "Dictation still uses the previous backend; no whisper.cpp build is "
                f"published for this llama.cpp release on {backend} yet."
            ),
        }
    if not follow:
        result["message"] = f"Re-paired whisper.cpp with the {backend} backend."
    elif result.get("to_tag") == before.get("release_tag"):
        result["message"] = ""
    return result


def _choice_record() -> Path:
    from utils.paths.storage_roots import studio_root
    return studio_root() / _CHOICE_RECORD_NAME


def _record_installed() -> None:
    try:
        record = _choice_record()
        if record.parent.is_dir() and not record.exists():
            record.write_text("installed\n", encoding = "utf-8")
    except Exception as exc:  # noqa: BLE001
        logger.debug("whisper update: could not record the install", error = str(exc))


def first_install_dir() -> Optional[Path]:
    from core.inference.stt_ggml_sidecar import _managed_whisper_cpp_dir

    if (
        any(os.environ.get(name) for name in _SETUP_SKIP_VARS)
        or os.environ.get("UNSLOTH_SKIP_WHISPER_INSTALL") == "1"
        or update_checks_disabled()
        or _choice_record().exists()
    ):
        return None
    install_dir = _managed_whisper_cpp_dir()
    # Only an absent or empty folder is ours to fill; a broken or foreign one is setup's to judge.
    if os.path.lexists(install_dir) and not (
        install_dir.is_dir() and not any(install_dir.iterdir())
    ):
        return None
    return install_dir


def _first_install_plan(plan: dict, *, force_refresh: bool) -> dict:
    install_dir = first_install_dir()
    if install_dir is None:
        return plan
    script = _installer_script()
    latest = latest_published_release(DEFAULT_PUBLISHED_REPO, force_refresh = force_refresh)
    if script is None or latest is None:
        return plan
    assets = latest_release_assets(DEFAULT_PUBLISHED_REPO, force_refresh = force_refresh)
    size = None
    if assets:
        size = next((assets[name] for name in assets if _host_slim_asset(name)), None)
        if size is None:
            return plan
    plan.update(
        status = {"installed_tag": None, "latest_tag": latest, "update_size_bytes": size},
        update_available = True,
        skip_reason = None,
        phase = {
            "install_dir": install_dir,
            "repo": DEFAULT_PUBLISHED_REPO,
            "asset": None,
            # Unset and unpinned like setup: the installer detects the backend and picks the release that pairs.
            "backend": None,
            "script": script,
            "pin_release_tag": None,
            "first_install": True,
        },
    )
    return plan


_HEAL_RETRY_SECONDS = 3600.0
_heal_lock = threading.Lock()
_heal_not_before = 0.0


def heal_missing_install(model: Optional[str] = None) -> bool:
    global _heal_not_before
    try:
        if _find_binary() is not None or time.monotonic() < _heal_not_before:
            return False
        from utils import llama_cpp_update

        # Polled every 500 ms during an update: each poll would run a GitHub lookup.
        if llama_cpp_update._operation_lock.locked():
            return False
        if not _heal_lock.acquire(blocking = False):
            return False
        try:
            _heal_not_before = time.monotonic() + _HEAL_RETRY_SECONDS
            threading.Thread(
                target = _heal, args = (model,), name = "whisper-cpp-heal", daemon = True
            ).start()
        except BaseException:
            _heal_lock.release()
            raise
        return True
    except Exception as exc:  # noqa: BLE001
        logger.debug("whisper heal: could not start", error = str(exc))
        return False


def _heal(model: Optional[str]) -> None:
    global _heal_not_before
    try:
        phase = _first_install_plan({"phase": None}, force_refresh = False)["phase"]
        if phase is None:
            return
        if _transformers_download_active() or (model is None and _transformers_only_models()):
            _heal_not_before = 0.0
            return
        if not (_resolve_prebuilt_for_host(force_refresh = True) or {}).get("prebuilt_available"):
            logger.info("whisper heal: no whisper.cpp release fits the installed llama.cpp yet")
            return
        if model is not None and not all(
            map(_fetch_whisper_cpp_model, _transformers_only_models(model))
        ):
            return
        from utils import llama_cpp_update

        if not llama_cpp_update._operation_lock.acquire(blocking = False):
            _heal_not_before = 0.0
            return
        try:
            # Again: a model fetched for Transformers meanwhile would read as not downloaded.
            if _transformers_download_active() or _transformers_only_models():
                _heal_not_before = 0.0
                return
            result = run_first_install_phase(phase, lambda *args, **kwargs: None)
        finally:
            llama_cpp_update._operation_lock.release()
        logger.info("whisper heal: finished", result = result.get("message") or result)
    except Exception as exc:  # noqa: BLE001
        logger.warning("whisper heal: failed", error = str(exc)[-500:])
    finally:
        _heal_lock.release()


def _lacks_whisper_cpp_file(model_id: str) -> bool:
    """Downloaded for Transformers only: whisper.cpp reads another file and would call it not downloaded."""
    from core.inference import stt_ggml_sidecar, stt_sidecar
    return (
        stt_sidecar.is_model_downloaded(model_id)
        and stt_ggml_sidecar._cached_model_path(model_id) is None
    )


def _transformers_download_active() -> bool:
    from core.inference import stt_sidecar
    return bool(stt_sidecar.download_status().get("downloading"))


def _transformers_only_models(first: Optional[str] = None) -> list[str]:
    from core.inference.stt_ggml_sidecar import GGML_STT_MODELS
    return sorted(filter(_lacks_whisper_cpp_file, GGML_STT_MODELS), key = lambda m: m != first)


def _fetch_whisper_cpp_model(model_id: str) -> bool:
    from core.inference import stt_ggml_sidecar

    logger.info("whisper heal: downloading the dictation model for whisper.cpp", model = model_id)
    stt_ggml_sidecar.start_model_download(model_id)
    while stt_ggml_sidecar.download_status().get("downloading"):
        time.sleep(1.0)
    return stt_ggml_sidecar._cached_model_path(model_id) is not None


def _host_slim_asset(name: str) -> bool:
    system = {"darwin": "macos", "win32": "windows"}.get(sys.platform, "linux")
    machine = platform.machine().lower()
    arch = {"amd64": "x64", "x86_64": "x64", "aarch64": "arm64", "arm64": "arm64"}.get(machine)
    return re.search(rf"-{system}-{arch}-slim\.(tar\.gz|zip)$", name) is not None


def chained_phase_plan(
    *, force_refresh: bool = False, paired_llama_will_update: bool = False
) -> dict:
    """Whisper's side of the combined llama+whisper update. Returns {status, update_available, skip_reason, phase}; only marker-managed installs chain, so whisper never blocks a llama update. Never raises; failures degrade to a skip."""
    binary = _find_binary()
    if _active_install_is_local_link(binary):
        return {
            "status": _local_link_status(),
            "update_available": False,
            "skip_reason": "local_link",
            "phase": None,
        }
    marker = read_install_marker(binary)
    if marker is None:
        # No marker: whisper is absent or a source/custom build. The standalone utils API can update source builds; the chain does not.
        plan = {
            "status": None,
            "update_available": False,
            "skip_reason": "source_build" if binary else "not_installed",
            "phase": None,
        }
        if binary is None and paired_llama_will_update:
            try:
                return _first_install_plan(plan, force_refresh = force_refresh)
            except Exception as exc:  # noqa: BLE001
                logger.debug("whisper update: first install plan failed", error = str(exc))
        return plan
    _record_installed()
    status = get_update_status(force_refresh = force_refresh)
    plan: dict = {"status": status, "update_available": False, "skip_reason": None, "phase": None}
    if not status.get("update_available"):
        # Skew note: a slim install's hardlinks to the old llama ggml inodes are still the build whisper was installed against, so skipping needs no re-wiring.
        plan["skip_reason"] = "up_to_date"
        return plan
    # Going back, nothing is pinned: the installer picks the release that fits, and it must not be the one taken back.
    withdrawn = bool(status.get("withdrawn"))
    pin_release_tag = None if withdrawn else status.get("latest_tag")
    if marker.get("install_kind") == "slim" and not paired_llama_will_update:
        # A slim install can only be refreshed from a COMPLETED managed llama prebuilt, so ask the installer's read-only resolver: local links, markerless source builds and incomplete managed trees must not produce an Update button that can only fail.
        repo = marker.get("published_repo")
        # The offered release first: /releases/latest can lag it (#6219).
        for pin in (None,) if withdrawn or sys.platform == "darwin" else (pin_release_tag, None):
            resolved = _resolve_prebuilt_for_host(
                force_refresh = force_refresh,
                backend = marker.get("backend") if isinstance(marker.get("backend"), str) else None,
                published_repo = repo if repo != DEFAULT_PUBLISHED_REPO else None,
                published_release_tag = pin,
            )
            if (resolved or {}).get("prebuilt_available"):
                break
        fitting = (resolved or {}).get("release_tag")
        if not (resolved or {}).get("prebuilt_available") or (
            isinstance(fitting, str)
            and (
                fitting == marker.get("release_tag")
                if withdrawn
                else not is_behind(marker.get("release_tag"), fitting)
            )
        ):
            plan["skip_reason"] = "paired_llama_unavailable"
            return plan
        if isinstance(fitting, str) and fitting != status.get("latest_tag"):
            pin_release_tag = None if withdrawn else fitting
            plan["status"] = {**status, "latest_tag": fitting, "update_size_bytes": None}
    script = _installer_script()
    if script is None:
        plan["skip_reason"] = "installer_missing"
        return plan
    install_dir = _install_dir_for(binary)
    if install_dir is None:
        plan["skip_reason"] = "no_install_dir"
        return plan
    plan["update_available"] = True
    plan["phase"] = {
        "install_dir": install_dir,
        "repo": marker.get("published_repo") or DEFAULT_PUBLISHED_REPO,
        "asset": marker.get("asset"),
        "backend": marker.get("backend"),
        "script": script,
        # Install exactly the release the check offered: the unpinned "latest" sorts by commit date and can lag the published_at pick, reinstalling an older build in a loop (#6219). Not on macOS: the llama phase is unpinned there (walk-back to an os-compatible release), so pinning whisper to the newest tag could be an impossible pairing (min_os / requires_llama_tag) on every retry.
        "pin_release_tag": None if sys.platform == "darwin" else pin_release_tag,
    }
    if withdrawn:
        plan["phase"]["withdrawn"] = True
    return plan


def _phase_repaired_to_installed_llama(phase: dict) -> dict:
    """Point a slim phase at the backend the llama phase actually installed. The plan is built before that phase runs, so on a backend migration it still names the outgoing runtime: installing it would fetch a whisper build for a ggml that is no longer there, and pass the old asset's arch flags with it. A self-contained install carries its own ggml, so llama's backend is not its backend and it keeps its own."""
    backend, asset = _installed_llama_bundle()
    if not backend or backend == phase.get("backend"):
        return phase
    marker = read_install_marker(_find_binary())
    if not marker or marker.get("install_kind") != "slim":
        return phase
    logger.info(
        "whisper update: re-pairing the chained phase with the installed llama backend",
        was = phase.get("backend"),
        now = backend,
    )
    return {**phase, "backend": backend, "asset": asset}


def run_chained_phase_after_llama(phase: dict, set_progress) -> dict:
    """Make the pairing check chained_phase_plan deferred, now that llama is installed. The plan assumes the new llama supplies a workable pairing; that was false for ten days (llama reached b10687, whisper stayed on b10472-mix-4b653db), so the phase ran an install that could only exit 2 and failed a job llama had already won. An attempt that goes ahead still surfaces exit 2, which is what keeps an incompatible release actionable rather than a false success."""
    phase = _phase_repaired_to_installed_llama(phase)
    try:
        backend = phase.get("backend")
        repo = phase.get("repo")
        pin = phase.get("pin_release_tag")
        resolved = _resolve_prebuilt_for_host(
            force_refresh = True,
            backend = backend if isinstance(backend, str) else None,
            published_repo = repo if isinstance(repo, str) else None,
            published_release_tag = pin if isinstance(pin, str) else None,
        )
    except Exception as exc:
        logger.debug("whisper pairing pre-flight failed", error = str(exc))
        resolved = None
    # A POSITIVE incompatibility only: an unreachable API also reports prebuilt_available false, and a pre-flight that cannot answer must fail towards the install. Deliberately no test on the INSTALLED kind: a fat marker carries no install_kind, so gating on it skips the likeliest host.
    if (resolved or {}).get("unavailable_reason") == "incompatible":
        return {"skipped": True, "skip_reason": "paired_llama_unavailable"}
    return run_chained_phase(phase, set_progress)


def run_first_install_phase(phase: dict, set_progress) -> dict:
    """The llama.cpp update has already landed, so no failure here may fail the job."""
    # The llama asset names the AMD arch the installer's own probe can miss.
    phase = {**phase, "asset": _installed_llama_bundle()[1]}
    try:
        result = run_chained_phase_after_llama(phase, set_progress)
        if not result.get("skipped") and not result.get("to_tag"):
            raise RuntimeError("the installer finished without leaving a whisper.cpp runtime")
    except Exception as exc:  # noqa: BLE001
        logger.warning("whisper update: first install failed", error = str(exc)[-500:])
        return {
            "skipped": True,
            "skip_reason": "install_failed",
            "message": "whisper.cpp for dictation could not be installed. Run `unsloth studio update` to try again.",
        }
    if not result.get("skipped"):
        _record_installed()
        result["message"] = f"Installed whisper.cpp {result['to_tag']} for dictation."
    return result


def run_chained_phase(phase: dict, set_progress) -> dict:
    """Run the whisper phase of a combined update (spec from chained_phase_plan): same unload/install/cache-refresh path as the standalone job, reporting progress through the chained job's window rather than whisper's own."""
    return _install_latest(
        phase["install_dir"],
        phase["repo"],
        phase["asset"],
        phase["backend"],
        phase["script"],
        set_progress,
        pin_release_tag = phase.get("pin_release_tag"),
    )
