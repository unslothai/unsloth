# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Runtime-profile settings. Named execution stays disabled until integration is complete."""

from __future__ import annotations

from contextlib import contextmanager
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


def _enabled():
    if not RUNTIME_PROFILES_ENABLED:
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


def _probe_local_candidate(_candidate):
    # The production adapter is deliberately unavailable until the selected
    # binary's isolated environment, integrity key and bounded probes are wired.
    raise RuntimeError("Runtime validation is not enabled")


def _profile_options(registry):
    pinned = bool(stock_paths._environment_override()[1])
    options = [
        {"id": "default", "label": "Default", "availability": "default", "kind": "default"}
    ]
    for profile_id, entry in registry["entries"].items():
        instance = registry["instances"][entry["active_instance_id"]]
        last_probe = instance["last_probe"]
        build = last_probe.get("build")
        options.append({
            "id": profile_id,
            "label": entry["label"],
            "kind": entry["kind"],
            "approval_generation": entry["approval_generation"],
            "availability": "blocked" if pinned else "registered",
            # Registered is last-known approval, not proof of current bytes.
            "build": build if type(build) is int and build > 0 else None,
        })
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
            entries.append({
                **option,
                "path": instance["canonical_root"],
                "relative_executable": instance["approved_relative_exe"],
                "validated_at": instance["validated_at"],
            })
        return {"revision": registry["revision"], "profiles": entries}


@owner_router.post("/llama-runtime-profiles/preview")
def preview_local_runtime(
    payload: PreviewPayload,
    request: Request,
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    _owner_ui(via_api_key)
    with _runtime_errors():
        preview = _approvals.preview(
            _session_binding(request), payload.path, payload.label, payload.expected_revision,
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
        profile_id = _approvals.confirm(
            _session_binding(request), payload.reference, _probe_local_candidate,
            credential_guard = lambda: current_credential_write(credential),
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
        result = _approvals.confirm(
            _session_binding(request), payload.reference, _probe_local_candidate,
            expected_profile_id = profile_id,
            credential_guard = lambda: current_credential_write(credential),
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
