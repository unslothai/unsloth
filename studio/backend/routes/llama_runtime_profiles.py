# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Runtime-profile settings. Named execution stays disabled until integration is complete."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
import re
import hmac
import secrets

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, StrictStr

from auth.authentication import (
    authenticated_via_api_key,
    get_current_credential,
    get_current_subject,
)
from routes.provider_credentials import current_credential_write, require_ui_session
from utils import llama_runtime_profiles as profiles
from utils.prebuilt import prismml_managed_isolated as managed_test
from utils.prebuilt import (
    runtime_qualification as qualification,
    runtime_host_evidence as host_evidence,
)
from utils import llama_cpp_path_settings as stock_paths
from utils.account_context import current_account


# Release gate: enable only after selected-runtime resolution, native probes,
# managed installation and all policy acceptance tests are integrated.
RUNTIME_PROFILES_ENABLED = False
owner_router = APIRouter(dependencies = [Depends(get_current_subject)])
account_router = APIRouter(dependencies = [Depends(get_current_subject)])
_approvals = profiles.LocalRuntimeApprovals()
_session_key = secrets.token_bytes(32)


class _Request(BaseModel):
    model_config = ConfigDict(extra = "forbid")


class PreviewPayload(_Request):
    path: StrictStr = Field(min_length = 1, max_length = 32767)
    label: StrictStr = Field(min_length = 1, max_length = 64)
    expected_revision: int = Field(ge = 0, strict = True)
    profile_id: StrictStr | None = None


class ConfirmPayload(_Request):
    reference: StrictStr = Field(min_length = 1, max_length = 128)


class RenamePayload(_Request):
    label: StrictStr = Field(min_length = 1, max_length = 64)
    expected_revision: int = Field(ge = 0, strict = True)


class UnregisterPayload(_Request):
    expected_revision: int = Field(ge = 0, strict = True)


def named_launch_ready():
    if not RUNTIME_PROFILES_ENABLED:
        return False
    from core.inference.llama_cpp import LlamaCppBackend
    return LlamaCppBackend._NAMED_RUNTIME_LAUNCH_READY


def _enabled():
    if not RUNTIME_PROFILES_ENABLED and not managed_test.active():
        raise HTTPException(status_code = 404, detail = "Runtime profiles unavailable")


def _owner_ui(via_api_key: bool):
    require_ui_session(via_api_key)
    if not current_account().is_signed_in_owner:
        raise HTTPException(status_code = 403, detail = "Runtime management requires the owner UI")
    _enabled()


def _session_binding(request: Request) -> str:
    # The same bearer was validated by get_current_subject. Bind the preview
    # to a process-local keyed fingerprint, never store the credential itself.
    scheme, _, token = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() != "bearer" or not token:
        raise HTTPException(status_code = 403, detail = "An authenticated UI session is required")
    return hmac.digest(_session_key, token.encode("utf-8"), "sha256").hex()


@contextmanager
def _runtime_errors():
    try:
        yield
    except PermissionError:
        raise HTTPException(status_code = 403, detail = "Runtime action not authorized") from None
    except ValueError as exc:
        raise HTTPException(status_code = 400, detail = str(exc)) from None
    except RuntimeError as exc:
        raise HTTPException(status_code = 409, detail = str(exc)) from None


@dataclass(frozen = True)
class _ApprovedCandidateProbe:
    # Private, uncommitted approval; never accepted from a load request.
    executable: str
    library_dir: str
    allows_stock_recovery: bool = False


def _probe_local_candidate(
    candidate,
    *,
    credential_guard = nullcontext,
    managed_release = None,
):
    """Native validation only after the owner confirmation has been consumed.

    Recheck the exact reviewed bundle before and after every bounded execution.
    The registry/job publication still belongs to the approval transaction.
    A successful device list is an observation, not hardware qualification.
    """
    from core.inference.llama_cpp import LlamaCppBackend, _llama_lib_dir, _listed_device_rows
    from utils.llama_runtime_probe import run_selected_probe

    if not isinstance(candidate, profiles.BundleCandidate):
        raise RuntimeError("Runtime validation requires a reviewed candidate")

    def recheck():
        profiles._require_owner()
        profiles._check_environment_pin()
        try:
            actual = profiles.inspect_local_bundle(candidate.canonical_root)
        except (ValueError, OSError, RuntimeError):
            raise RuntimeError(
                "Runtime bundle changed or is unavailable; review it again"
            ) from None
        if actual != candidate:
            raise RuntimeError("Runtime bundle changed; review it again")

    recheck()
    try:
        root = Path(candidate.canonical_root).resolve(strict = True)
        binary = (root / candidate.relative_executable).resolve(strict = True)
        library = _llama_lib_dir(str(binary)).resolve(strict = True)
        if not binary.is_relative_to(root) or not library.is_relative_to(root):
            raise ValueError("Bundle escaped")
        runtime = _ApprovedCandidateProbe(str(binary), str(library))
        base = LlamaCppBackend._llama_server_env_for_binary(
            runtime.executable, verify_system_rocm = False
        )
        if managed_release is not None and managed_release.qualification.native is not None:
            base = qualification.restrict_loader_environment(runtime, managed_release, base)
    except (ValueError, OSError, RuntimeError):
        raise RuntimeError("Runtime bundle changed or is unavailable") from None

    def probe(args):
        recheck()
        with credential_guard(), _managed_admission_guard():
            pass
        try:
            result = run_selected_probe(runtime, args, base)
        except (OSError, ValueError, RuntimeError):
            raise RuntimeError("Runtime validation probe failed") from None
        recheck()
        with credential_guard(), _managed_admission_guard():
            pass
        if result.returncode != 0:
            raise RuntimeError("Runtime validation probe failed")
        return (result.stdout or "") + "\n" + (result.stderr or "")

    version = probe(("--version",))
    # Unknown source-build numbers are allowed; do not trust fork numbering
    # to imply an upstream feature or patch level.
    build_match = re.search(r"version:[^\r\n]*\bbuild\s+(\d+)\b", version) or re.search(
        r"version:\s*(\d+)\b(?!\.)", version
    )
    build = (
        int(build_match.group(1)) if build_match and 1 < int(build_match.group(1)) < 2**31 else None
    )
    managed_test.require_version(version, build)
    if managed_release is not None and managed_release.qualification.native is not None:
        host_evidence.require_version(managed_release, version, build)
    help_text = probe(("--help",))
    for flag in ("--model", "--host", "--port"):
        if not re.search(
            r"(?m)^\s*(?:-\S+(?:,\s*|\s+))?" + re.escape(flag) + r"(?=[\s,=]|$)", help_text
        ):
            raise RuntimeError(
                "Runtime validation help is incomplete; llama-server options are required"
            )
    rows = _listed_device_rows(probe(("--list-devices",)))
    if rows is None or len(rows) > 256 or len({ident.casefold() for ident, _ in rows}) != len(rows):
        raise RuntimeError("Runtime validation device list is incomplete")
    return profiles.ProbeEvidence("ready", build, len(rows), tuple(rows))


def _profile_options(registry):
    pinned = bool(stock_paths._environment_override()[1])
    options = [{"id": "default", "label": "Default", "availability": "default", "kind": "default"}]
    for profile_id, entry in registry["entries"].items():
        instance = registry["instances"][entry["active_instance_id"]]
        last_probe = instance["last_probe"]
        build = last_probe.get("build")
        blocked = pinned
        if not blocked and named_launch_ready():
            try:
                qualification.require_profile(profile_id, verify_bytes = False, fresh_host = False)
            except (ValueError, RuntimeError, OSError):
                blocked = True
        options.append(
            {
                "id": profile_id,
                "label": entry["label"],
                "kind": entry["kind"],
                "approval_generation": entry["approval_generation"],
                "availability": "blocked" if blocked else "registered",
                # Registered is last-known approval, not proof of current bytes.
                "build": build if type(build) is int and build > 0 else None,
            }
        )
    return options


@account_router.get("/llama-runtime-options")
def runtime_options():
    _enabled()
    try:
        registry = profiles.read_registry()
    except ValueError:
        # Corrupt named registry never disrupts stock Default discovery.
        return {
            "options": [
                {"id": "default", "label": "Default", "availability": "default", "kind": "default"}
            ],
            "registry_unavailable": True,
        }
    return {"options": _profile_options(registry), "registry_unavailable": False}


@owner_router.get("/llama-runtime-profiles")
def private_runtime_profiles(via_api_key: bool = Depends(authenticated_via_api_key)):
    _owner_ui(via_api_key)
    with _runtime_errors():
        registry = profiles.read_registry()
        entries = []
        for option in _profile_options(registry):
            if option["id"] == "default":
                continue
            entry = registry["entries"][option["id"]]
            instance = registry["instances"][entry["active_instance_id"]]
            entries.append(
                {
                    **option,
                    "path": instance["canonical_root"],
                    "relative_executable": instance["approved_relative_exe"],
                    "validated_at": instance["validated_at"],
                }
            )
        return {"revision": registry["revision"], "profiles": entries}


@owner_router.post("/llama-runtime-profiles/preview")
def preview_local_runtime(
    payload: PreviewPayload,
    request: Request,
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    _owner_ui(via_api_key)
    with _runtime_errors():
        managed_test.deny_local_changes()
    with _runtime_errors():
        preview = _approvals.preview(
            _session_binding(request),
            payload.path,
            payload.label,
            payload.expected_revision,
            profile_id = payload.profile_id,
        )
        return {
            "reference": preview.reference,
            "path": preview.candidate.canonical_root,
            "relative_executable": preview.candidate.relative_executable,
            "label": preview.label,
            "profile_id": preview.profile_id,
            "expected_revision": preview.expected_revision,
        }


@owner_router.post("/llama-runtime-profiles")
def confirm_local_runtime(
    payload: ConfirmPayload,
    request: Request,
    via_api_key: bool = Depends(authenticated_via_api_key),
    credential: tuple = Depends(get_current_credential),
):
    _owner_ui(via_api_key)
    with _runtime_errors():
        managed_test.deny_local_changes()
    with _runtime_errors():
        profile_id = _approvals.confirm(
            _session_binding(request),
            payload.reference,
            lambda candidate: _probe_local_candidate(
                candidate, credential_guard = lambda: current_credential_write(credential)
            ),
            credential_guard = lambda: _runtime_credential_guard(credential),
        )
        return {"id": profile_id}


@owner_router.post("/llama-runtime-profiles/{profile_id}/revalidate")
def revalidate_local_runtime(
    profile_id: str,
    payload: ConfirmPayload,
    request: Request,
    via_api_key: bool = Depends(authenticated_via_api_key),
    credential: tuple = Depends(get_current_credential),
):
    _owner_ui(via_api_key)
    with _runtime_errors():
        managed_test.deny_local_changes()
    with _runtime_errors():
        result = _approvals.confirm(
            _session_binding(request),
            payload.reference,
            lambda candidate: _probe_local_candidate(
                candidate, credential_guard = lambda: current_credential_write(credential)
            ),
            expected_profile_id = profile_id,
            credential_guard = lambda: _runtime_credential_guard(credential),
        )
        return {"id": result}


@owner_router.put("/llama-runtime-profiles/{profile_id}")
def rename_local_runtime(
    profile_id: str,
    payload: RenamePayload,
    via_api_key: bool = Depends(authenticated_via_api_key),
    credential: tuple = Depends(get_current_credential),
):
    _owner_ui(via_api_key)
    with _runtime_errors(), current_credential_write(credential):
        _approvals.rename(profile_id, payload.label, payload.expected_revision)
    return {"id": profile_id}


@owner_router.delete("/llama-runtime-profiles/{profile_id}")
def unregister_runtime(
    profile_id: str,
    payload: UnregisterPayload,
    via_api_key: bool = Depends(authenticated_via_api_key),
    credential: tuple = Depends(get_current_credential),
):
    _owner_ui(via_api_key)
    with _runtime_errors(), current_credential_write(credential):
        _approvals.unregister(profile_id, payload.expected_revision)
    return {"id": profile_id}


# Managed catalog commands share the same authenticated settings router and
# disabled release gate as the local profile flow.
from utils.prebuilt import runtime_catalog as managed_catalog
from utils.prebuilt import runtime_commands as managed_commands
from utils.prebuilt import runtime_install as managed_install

_managed_approvals = managed_commands.ManagedRuntimeApprovals()


def _load_managed_catalog():
    if managed_test.active():
        return managed_test.load_catalog()
    return managed_catalog.load_bundled_catalog()


class ManagedPreviewPayload(_Request):
    action: StrictStr = Field(min_length = 1, max_length = 16)
    distribution_id: StrictStr = Field(min_length = 1, max_length = 128)
    release_key: StrictStr | None = Field(default = None, max_length = 128)
    target_id: StrictStr | None = Field(default = None, max_length = 36)
    expected_revision: int = Field(ge = 0, strict = True)
    expected_generation: int | None = Field(default = None, ge = 1, strict = True)
    label: StrictStr | None = Field(default = None, min_length = 1, max_length = 64)
    retained_id: StrictStr | None = Field(default = None, max_length = 36)


def _managed_host(manifest = None, *, fresh = False):
    if managed_test.active():
        return managed_test.host_tuple()
    return host_evidence.catalog_context(
        _load_managed_catalog() if manifest is None else manifest, fresh = fresh
    )


@contextmanager
def _managed_admission_guard():
    from utils.llama_cpp_update import runtime_catalog_checkpoint
    with runtime_catalog_checkpoint():
        profiles._check_environment_pin()
        yield


@contextmanager
def _runtime_credential_guard(credential):
    with current_credential_write(credential), _managed_admission_guard():
        yield


def _finish_unstarted_dispatch(session, record):
    """Best effort; never overwrite a live or advanced worker's outcome."""
    try:
        failed = managed_install.fail_unstarted_job(session, record)
        if failed is not None:
            return managed_commands.sanitized_job(failed)
    except Exception:
        # Do not publish private native paths, credentials or raw exception text.
        import logging
        logging.getLogger(__name__).warning("Runtime installer recovery deferred")
    return None


def _start_managed_dispatch(session, record, *, name, work):
    from utils.account_context import account_thread
    import logging

    def guarded():
        try:
            work()
        except Exception:
            _finish_unstarted_dispatch(session, record)
            logging.getLogger(__name__).warning("Runtime installer worker stopped")

    try:
        account_thread(target = guarded, daemon = True, name = name).start()
    except Exception:
        terminal = _finish_unstarted_dispatch(session, record)
        if terminal is not None:
            return terminal
        raise RuntimeError("Runtime installer could not start; recovery is pending") from None
    return None


def _dispatch_managed_stage(session, record, release, credential):
    def work():
        if managed_test.active():
            managed_test.fresh_host()
        if release.qualification.native is not None:
            host = host_evidence.catalog_context(_load_managed_catalog(), fresh = True)
            if (
                dict(host.statuses).get(release.key) != "eligible"
                and dict(host.statuses).get(release.key) != "awaiting_device_validation"
            ):
                raise RuntimeError("Reviewed runtime release does not match the host")
        managed_install.stage_install_job(
            session,
            record["job_id"],
            release,
            catalog_version = record["catalog_version"],
            credential_guard = lambda: current_credential_write(credential),
            admission_guard = _managed_admission_guard,
        )

    return _start_managed_dispatch(session, record, name = "runtime-install-stage", work = work)


def _dispatch_managed_activation(session, record, release, digest, credential):
    def work():
        if managed_test.active():
            managed_test.fresh_host()
        if release.qualification.native is not None:
            qualification.require_host(release)
        with _managed_admission_guard():
            pass
        root = managed_install.prepare_studio_managed_root()
        managed_install.activate_candidate(
            session,
            root,
            record["job_id"],
            release,
            catalog_version = record["catalog_version"],
            expected_sequence = record["sequence"],
            approved_digest = digest,
            probe = lambda candidate: _probe_local_candidate(
                candidate,
                credential_guard = lambda: current_credential_write(credential),
                managed_release = release,
            ),
            credential_guard = lambda: _runtime_credential_guard(credential),
        )

    return _start_managed_dispatch(session, record, name = "runtime-install-activate", work = work)


@owner_router.get("/llama-runtime-catalog")
def private_managed_catalog(
    request: Request, via_api_key: bool = Depends(authenticated_via_api_key)
):
    _owner_ui(via_api_key)
    with _runtime_errors():
        manifest = _load_managed_catalog()
        return managed_commands.catalog_view(
            _session_binding(request), manifest, _managed_host(manifest)
        )


@owner_router.post("/llama-runtime-installs/preview")
def preview_managed_install(
    payload: ManagedPreviewPayload,
    request: Request,
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    _owner_ui(via_api_key)
    with _runtime_errors():
        manifest = _load_managed_catalog()
        return _managed_approvals.preview(
            _session_binding(request),
            manifest,
            _managed_host(manifest, fresh = True),
            **payload.model_dump(),
        )


@owner_router.post("/llama-runtime-installs")
def confirm_managed_install(
    payload: ConfirmPayload,
    request: Request,
    via_api_key: bool = Depends(authenticated_via_api_key),
    credential: tuple = Depends(get_current_credential),
):
    _owner_ui(via_api_key)
    with _runtime_errors():
        session = _session_binding(request)
        manifest = _load_managed_catalog()
        record, release = _managed_approvals.confirm(
            session,
            payload.reference,
            manifest,
            _managed_host(manifest, fresh = True),
            lambda: current_credential_write(credential),
        )
        terminal = _dispatch_managed_stage(session, record, release, credential)
        return terminal if terminal is not None else managed_commands.sanitized_job(record)


@owner_router.get("/llama-runtime-installs/{job_id}")
def private_managed_install_status(
    job_id: str,
    request: Request,
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    _owner_ui(via_api_key)
    with _runtime_errors():
        return _managed_approvals.status(_session_binding(request), job_id)


@owner_router.post("/llama-runtime-installs/{job_id}/approve")
def approve_managed_install(
    job_id: str,
    payload: ConfirmPayload,
    request: Request,
    via_api_key: bool = Depends(authenticated_via_api_key),
    credential: tuple = Depends(get_current_credential),
):
    _owner_ui(via_api_key)
    with _runtime_errors():
        session = _session_binding(request)
        manifest = _load_managed_catalog()
        record, release, digest = _managed_approvals.consume_second(
            session,
            job_id,
            payload.reference,
            manifest,
            _managed_host(manifest, fresh = True),
            lambda: current_credential_write(credential),
        )
        terminal = _dispatch_managed_activation(session, record, release, digest, credential)
        return terminal if terminal is not None else record


@owner_router.post("/llama-runtime-installs/{job_id}/cancel")
def cancel_managed_install(
    job_id: str,
    request: Request,
    via_api_key: bool = Depends(authenticated_via_api_key),
    credential: tuple = Depends(get_current_credential),
):
    _owner_ui(via_api_key)
    with _runtime_errors():
        session = _session_binding(request)
        with current_credential_write(credential):
            record = managed_install.request_cancel(session, job_id)
        # An inactive review has no worker to observe the cancellation. A live
        # worker holds the OS lock and must finish its own cancellation.
        if record["phase"] in {"confirmed", "awaiting_approval"}:
            terminal = _finish_unstarted_dispatch(session, record)
            if terminal is not None:
                return terminal
        return managed_commands.sanitized_job(record)
