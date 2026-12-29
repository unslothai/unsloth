# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Private selected llama.cpp runtime snapshots; no native execution here."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import hmac
from pathlib import Path
import secrets

from utils import llama_cpp_path_settings as stock
from utils import llama_runtime_profiles as profiles


_REVISION_SECRET = secrets.token_bytes(32)


@dataclass(frozen = True)
class SelectedRuntimeKey:
    profile_id: str
    approval_generation: int
    executable: str | None = field(repr = False)
    binary_revision: tuple = field(repr = False)
    approved_key: profiles.RuntimeKey | None = field(default = None, repr = False)
    default_authority: tuple | None = field(default = None, repr = False)


@dataclass(frozen = True)
class ResolvedRuntime:
    key: SelectedRuntimeKey = field(repr = False)
    library_dir: str | None = field(repr = False)

    @property
    def executable(self):
        return self.key.executable

    @property
    def allows_stock_recovery(self):
        return self.key.profile_id == "default"

    @property
    def public_revision(self):
        # Stable only within this backend lifetime. Never expose raw paths,
        # file stamps, approval manifests or environment values as a token.
        key = self.key
        identity = (
            key.profile_id,
            key.approval_generation,
            key.executable,
            key.binary_revision,
            key.approved_key,
            key.default_authority,
            self.library_dir,
        )
        return hmac.new(
            _REVISION_SECRET, repr(identity).encode("utf-8"), hashlib.sha256
        ).hexdigest()


def _default_authority():
    return (
        stock.custom_llama_cpp_path_revision(),
        stock._environment_override(),
        str(stock.get_stored_custom_llama_cpp_path() or ""),
    )


def assert_current_authority(runtime: ResolvedRuntime):
    """Short registry/settings recheck only; slow verification is separate."""
    key = runtime.key
    with stock.llama_cpp_path_selection_guard():
        if key.profile_id == "default":
            if _default_authority() != key.default_authority:
                raise RuntimeError("Default llama.cpp runtime changed; refresh and try again")
        elif profiles.get_named_runtime_key(key.profile_id) != key.approved_key:
            raise RuntimeError("Selected llama.cpp runtime changed; refresh and try again")


def runtime_matches(resident: ResolvedRuntime | None, planned: ResolvedRuntime | None) -> bool:
    """Compare successful launch identity with the desired plan, not model name.

    Only an unversioned Default request can reuse a legacy Default resident.
    A named profile must have a proven current full key on both sides. The
    stock binary-change check still owns legacy Default compatibility.
    """
    if planned is None:
        return resident is None or resident.key.profile_id == "default"
    if resident is None or resident.key != planned.key:
        return False
    try:
        assert_current_authority(planned)
    except (ValueError, OSError, RuntimeError):
        return False
    return True


def resolve_runtime(
    selected,
    *,
    find_default,
    launch_path,
    binary_revision,
    library_dir,
    parallel_reviewed = False,
) -> ResolvedRuntime:
    """Capture one immutable planning identity and validate named approved bytes.

    Default delegates to the existing finder/wrapper policy, including missing
    binary handling. Named choices never invoke the Default finder or wrapper
    fallback. No caller-supplied paths are accepted. Callbacks are internal
    backend methods, not request fields. No locks held across slow hashing.
    """
    selected = "default" if selected is None else profiles.validate_runtime_id(selected)
    with stock.llama_cpp_path_selection_guard():
        if selected == "default":
            authority = _default_authority()
            approved = None
        else:
            authority = None
            approved = profiles.get_named_runtime_key(selected)
    if approved is None:
        binary = find_default()
        executable = launch_path(binary) if binary else None
        stamp = tuple(binary_revision(executable)) if executable else ()
        libraries = str(library_dir(executable)) if executable else None
        key = SelectedRuntimeKey(
            "default", authority[0], executable, stamp, default_authority = authority
        )
    else:
        executable = str(approved.executable)
        try:
            before = tuple(binary_revision(executable))
            candidate = None
            if parallel_reviewed:
                from utils.prebuilt.runtime_qualification import inspect_catalog_bound_runtime
                candidate = inspect_catalog_bound_runtime(approved)
            if candidate is None:
                candidate = profiles.inspect_local_bundle(approved.canonical_root)
            if (
                candidate.canonical_root != approved.canonical_root
                or candidate.relative_executable != approved.relative_executable
                or candidate.bundle_digest != approved.bundle_digest
            ):
                raise ValueError("mismatched bundle")
            after = tuple(binary_revision(executable))
            if not before or before != after:
                raise ValueError("mismatched executable revision")
            resolved_lib = Path(library_dir(executable)).resolve(strict = True)
            if not resolved_lib.is_relative_to(Path(approved.canonical_root)):
                raise ValueError("library directory escaped approved bundle")
            libraries = str(resolved_lib)
        except (OSError, ValueError, RuntimeError):
            raise RuntimeError(
                "Selected llama.cpp runtime bytes changed or are unavailable; revalidate the profile"
            ) from None
        key = SelectedRuntimeKey(
            selected, approved.approval_generation, executable, after, approved_key = approved
        )
    result = ResolvedRuntime(key, libraries)
    assert_current_authority(result)
    return result


def named_runtime_restore_key(backend):
    """Capture the successful named launch, without storing its private path."""
    runtime = getattr(getattr(backend, "last_load_intent", None), "runtime", None)
    if runtime is None or runtime.allows_stock_recovery:
        return None
    return (runtime.key.profile_id, runtime.public_revision)


def resident_runtime_metadata(runtime: ResolvedRuntime | None, *, loaded: bool) -> dict:
    """Sanitized successful identity; authority check is cheap and never probes."""
    if not loaded:
        return dict(llama_runtime_id = None, llama_runtime_revision = None, llama_runtime_stale = None)
    if runtime is None:
        return dict(
            llama_runtime_id = "default", llama_runtime_revision = None, llama_runtime_stale = None
        )
    stale = False
    try:
        assert_current_authority(runtime)
    except (ValueError, OSError, RuntimeError):
        stale = True
    return dict(
        llama_runtime_id = runtime.key.profile_id,
        llama_runtime_revision = runtime.public_revision,
        llama_runtime_stale = stale,
    )
