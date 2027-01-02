# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Verifies Tauri native path grants: HMAC over the original payload bytes, then re-stats the path."""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import importlib
import json
import os
import secrets
import stat as _stat_module
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Collection, Iterable, Iterator, Mapping

LEASE_SECRET_ENV = "UNSLOTH_STUDIO_NATIVE_PATH_LEASE_SECRET"
# Spelled out, not imported from utils/worker_stderr.py, to keep this module's import graph stdlib only.
STDERR_MIRROR_KWARG = "unsloth_stderr_mirror_path"
_MAX_NATIVE_PATH_REDACTIONS = 100
_MAX_NATIVE_PATH_LABELS = 10_000
_MIN_LEASE_SECRET_BYTES = 32
_WINDOWS_STAT_USES_FILE_ID_INFO = os.name == "nt" and sys.version_info >= (3, 12)

_REPLAY_LOCK = threading.Lock()
_USED_NONCES: dict[str, int] = {}
_REDACTION_LOCK = threading.Lock()
_NATIVE_PATH_REDACTIONS: list[str] = []
_NATIVE_PATH_LABELS: dict[str, str] = {}
_NATIVE_PATH_ENV_LOCK = threading.RLock()
_SECRET_INIT_LOCK = threading.Lock()
_CACHED_LEASE_SECRET: bytes | None = None
# Memory only: used nonces do not survive a restart, so the key must not either.
_GENERATED_LEASE_SECRET: bytes | None = None
_SCRUB_REFCOUNT = 0
_SCRUB_SAVED_SECRET: str | None = None


class NativePathLeaseError(ValueError):
    """Raised when a native path grant is missing, invalid, or unsafe."""


def native_gguf_companion_parent_allowed(
    companion_path: str | Path,
    gguf_path: str | Path,
    *,
    allowed_subdirs: Collection[str] = (),
    mtp_search_root: str | Path | None = None,
) -> bool:
    """Accepts a companion beside the weight or in one of allowed_subdirs, so each kind stays separate."""
    companion_parent = Path(companion_path).resolve(strict = True).parent
    gguf_parent = Path(gguf_path).resolve(strict = True).parent
    if companion_parent == gguf_parent:
        return True
    permitted = {name.casefold() for name in allowed_subdirs}
    if companion_parent.name.casefold() not in permitted:
        return False
    allowed_roots = {gguf_parent}
    if mtp_search_root is not None:
        search_root = Path(mtp_search_root).resolve(strict = True)
        if search_root in {gguf_parent, gguf_parent.parent}:
            allowed_roots.add(search_root)
    return companion_parent.parent in allowed_roots


@dataclass(frozen = True)
class NativePathGrant:
    operation: str
    canonical_path: Path
    path_kind: str
    path_type: str
    source_kind: str
    token_id_hash: str
    display_label: str
    expires_at_ms: int
    size_bytes: int | None
    modified_ms: int | None
    device_id: int | None
    file_id: int | None


def native_path_leases_supported() -> bool:
    try:
        _decode_secret()
    except NativePathLeaseError:
        return False
    return True


def native_path_lease_key() -> str:
    """The key grants are checked with, made on first use when no Desktop app passed one at start."""
    global _GENERATED_LEASE_SECRET
    with _SECRET_INIT_LOCK:
        if _GENERATED_LEASE_SECRET is None:
            _GENERATED_LEASE_SECRET = secrets.token_bytes(_MIN_LEASE_SECRET_BYTES)
    return base64.urlsafe_b64encode(_decode_secret()).rstrip(b"=").decode("ascii")


def child_env_without_native_path_secret(env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return a child-process env with the native path lease secret removed."""

    if env is None:
        with _NATIVE_PATH_ENV_LOCK:
            cleaned = dict(os.environ)
    else:
        cleaned = dict(env)
    cleaned.pop(LEASE_SECRET_ENV, None)
    return cleaned


def run_without_native_path_secret(
    target: Callable[..., Any] | str, *args: Any, **kwargs: Any
) -> Any:
    """Run a multiprocessing child target without the native path lease secret."""

    # Pop first, so a child dying before its entrypoint is explainable.
    _stderr_mirror_path = kwargs.pop(STDERR_MIRROR_KWARG, None)
    if _stderr_mirror_path:
        try:
            from utils.worker_stderr import install_worker_stderr_mirror
            install_worker_stderr_mirror(_stderr_mirror_path)
        except Exception:
            pass

    # Two try blocks: a combined import would lose parent-death binding on old versions.
    try:
        from utils.process_lifetime import bind_current_process_to_parent_lifetime
        bind_current_process_to_parent_lifetime()
    except Exception:
        pass
    try:
        # Clear the worker's daemon policy so HF prefetch can spawn (#9094).
        from utils.process_lifetime import allow_child_processes
        allow_child_processes()
    except Exception:
        pass
    try:
        from utils.security.postscript import install as pictures_without_ghostscript
        pictures_without_ghostscript()
    except Exception:
        pass
    try:
        from utils.windows_power import full_speed_without_window
        full_speed_without_window()
    except Exception:
        pass

    global _CACHED_LEASE_SECRET, _GENERATED_LEASE_SECRET, _SCRUB_SAVED_SECRET
    os.environ.pop(LEASE_SECRET_ENV, None)
    _CACHED_LEASE_SECRET = None
    _GENERATED_LEASE_SECRET = None
    _SCRUB_SAVED_SECRET = None
    if isinstance(target, str):
        function_name, environment, *args = args
        for key, value in environment.items():
            os.environ[key] = value

    try:
        from utils.subprocess_compat import (
            run_without_science_packages,
            survive_refused_windows_libraries,
        )
        survive_refused_windows_libraries()
        run_without_science_packages()
    except Exception:
        pass

    # Before transformers is imported: a late sentencepiece sentinel breaks tokenizer loads.
    try:
        from utils.sentencepiece_guard import disable_sentencepiece_on_windows
        disable_sentencepiece_on_windows()
    except Exception:
        pass

    if isinstance(target, str):
        target = getattr(importlib.import_module(target), function_name)
    return target(*args, **kwargs)


@contextmanager
def native_path_secret_removed_for_child_start() -> Iterator[None]:
    global _SCRUB_REFCOUNT, _SCRUB_SAVED_SECRET, _CACHED_LEASE_SECRET
    with _NATIVE_PATH_ENV_LOCK:
        if _SCRUB_REFCOUNT == 0:
            _SCRUB_SAVED_SECRET = os.environ.pop(LEASE_SECRET_ENV, None)
            _CACHED_LEASE_SECRET = None
        _SCRUB_REFCOUNT += 1
        try:
            yield
        finally:
            _SCRUB_REFCOUNT -= 1
            if _SCRUB_REFCOUNT == 0 and _SCRUB_SAVED_SECRET is not None:
                os.environ[LEASE_SECRET_ENV] = _SCRUB_SAVED_SECRET
                _SCRUB_SAVED_SECRET = None


def verify_native_path_lease(
    lease: str | None,
    *,
    operation: str,
    expected_kind: str | None = None,
    expected_path_type: str | None = None,
    allowed_suffixes: Iterable[str] | None = None,
    consume: bool = True,
) -> NativePathGrant:
    if not lease:
        raise NativePathLeaseError("Native path grant is required.")

    secret = _decode_secret()
    payload_b64, signature_b64 = _split_lease(lease)
    expected_signature = hmac.new(
        secret,
        payload_b64.encode("ascii"),
        hashlib.sha256,
    ).digest()
    supplied_signature = _b64decode(signature_b64)
    if not hmac.compare_digest(expected_signature, supplied_signature):
        raise NativePathLeaseError("Native path grant signature is invalid.")

    payload = _decode_payload(payload_b64)
    _validate_payload(payload, operation = operation, expected_kind = expected_kind)

    path = Path(str(payload["canonical_path"]))
    dropped = payload["path_kind"] == "attachment" and payload["source_kind"] == "drop"
    dialog_folder = (
        payload["operation"] == "link-documents"
        and payload["path_kind"] == "document-folder"
        and payload["path_type"] == "directory"
        and payload["source_kind"] == "dialog"
    )
    _reject_network_or_device_path(path, allow_share = dropped, allow_wsl_share = dialog_folder)
    try:
        signed_lstat = os.lstat(path)
    except OSError as exc:
        raise NativePathLeaseError("Native path is no longer accessible.") from exc
    if _stat_module.S_ISLNK(signed_lstat.st_mode):
        raise NativePathLeaseError("Native path is no longer a regular file.")
    try:
        resolved = path.resolve(strict = True)
    except OSError as exc:
        raise NativePathLeaseError("Native path is no longer accessible.") from exc
    _reject_network_or_device_path(resolved, allow_share = dropped, allow_wsl_share = dialog_folder)
    if not _same_native_path(resolved, path):
        raise NativePathLeaseError("Native path grant no longer resolves to the selected path.")

    identity_options = _identity_options(payload)
    grant = NativePathGrant(
        operation = str(payload["operation"]),
        canonical_path = resolved,
        path_kind = str(payload["path_kind"]),
        path_type = str(payload["path_type"]),
        source_kind = str(payload["source_kind"]),
        token_id_hash = str(payload["token_id_hash"]),
        display_label = str(payload.get("display_label") or resolved.name),
        expires_at_ms = _required_int(payload, "expires_at_ms"),
        size_bytes = _optional_int(payload.get("size_bytes")),
        modified_ms = _optional_int(payload.get("modified_ms")),
        device_id = identity_options[0][0] if identity_options else None,
        file_id = identity_options[0][1] if identity_options else None,
    )

    if expected_path_type and grant.path_type != expected_path_type:
        raise NativePathLeaseError("Native path grant has the wrong path type.")
    suffixes = tuple(s.lower() for s in (allowed_suffixes or ()))
    if suffixes and resolved.suffix.lower() not in suffixes:
        raise NativePathLeaseError("Native path grant has an unsupported file type.")

    current_identity = _validate_current_stat(grant, identity_options)
    if current_identity is not None:
        grant = replace(grant, device_id = current_identity[0], file_id = current_identity[1])
    if consume:
        _consume_nonce(str(payload["nonce"]), grant.expires_at_ms)
    _remember_native_path_for_redaction(str(resolved), grant.display_label)
    return grant


def release_native_path_lease(lease: str) -> None:
    """Only for a self-verified lease, after the caller undid what it read."""
    payload = _decode_payload(_split_lease(lease)[0])
    with _REPLAY_LOCK:
        _USED_NONCES.pop(str(payload.get("nonce")), None)


def display_label_for_native_path(value: str | None) -> str | None:
    if not value:
        return value
    with _REDACTION_LOCK:
        return _NATIVE_PATH_LABELS.get(value, value)


def is_registered_native_path_label(path_value: str | None, label: str | None) -> bool:
    if not path_value or not label:
        return False
    with _REDACTION_LOCK:
        return _NATIVE_PATH_LABELS.get(path_value) == label


@lru_cache(maxsize = _MAX_NATIVE_PATH_REDACTIONS)
def _native_path_log_spellings(path: str) -> tuple[str, ...]:
    forward = path.replace("\\", "/")
    spellings = {path, forward, path.replace("/", "\\")}
    if len(forward) >= 3 and forward[0].isalpha() and forward[1:3] == ":/":
        # Unsloth's private WSL guest mounts Windows drives under /mnt.
        spellings.add(f"/mnt/{forward[0].lower()}/{forward[3:]}")
    return tuple(spellings)


def redact_native_paths(value: str) -> str:
    # No lock: a finalizer that logs may need it on this thread. sorted() copies in one step; writers only append/trim.
    paths = sorted(_NATIVE_PATH_REDACTIONS, key = len, reverse = True)
    redacted = value
    for path in paths:
        for variant in _native_path_log_spellings(path):
            if variant:
                redacted = redacted.replace(variant, "<native_path>")
    return redacted


def _decode_secret() -> bytes:
    global _CACHED_LEASE_SECRET
    if _CACHED_LEASE_SECRET is not None:
        return _CACHED_LEASE_SECRET
    with _SECRET_INIT_LOCK:
        if _CACHED_LEASE_SECRET is not None:
            return _CACHED_LEASE_SECRET
        with _NATIVE_PATH_ENV_LOCK:
            encoded = os.environ.get(LEASE_SECRET_ENV)
            if encoded is None and _SCRUB_SAVED_SECRET is not None:
                encoded = _SCRUB_SAVED_SECRET
        if not encoded:
            if _GENERATED_LEASE_SECRET is not None:
                return _GENERATED_LEASE_SECRET
            raise NativePathLeaseError("Native path grants require the managed desktop backend.")
        try:
            secret = _b64decode(encoded)
        except Exception as exc:
            raise NativePathLeaseError("Native path grant secret is invalid.") from exc
        if len(secret) < _MIN_LEASE_SECRET_BYTES:
            raise NativePathLeaseError("Native path grant secret is invalid.")
        _CACHED_LEASE_SECRET = secret
        return secret


def _split_lease(lease: str) -> tuple[str, str]:
    if not isinstance(lease, str):
        raise NativePathLeaseError("Native path grant has an invalid format.")
    try:
        lease.encode("ascii")
    except UnicodeEncodeError as exc:
        raise NativePathLeaseError("Native path grant has an invalid format.") from exc
    parts = lease.split(".")
    if len(parts) != 2 or not parts[0] or not parts[1]:
        raise NativePathLeaseError("Native path grant has an invalid format.")
    return parts[0], parts[1]


def _decode_payload(payload_b64: str) -> dict[str, Any]:
    try:
        payload = json.loads(_b64decode(payload_b64).decode("utf-8"))
    except Exception as exc:
        raise NativePathLeaseError("Native path grant payload is invalid.") from exc
    if not isinstance(payload, dict):
        raise NativePathLeaseError("Native path grant payload is invalid.")
    return payload


def _validate_payload(
    payload: dict[str, Any], *, operation: str, expected_kind: str | None
) -> None:
    required = (
        "version",
        "operation",
        "canonical_path",
        "path_kind",
        "path_type",
        "source_kind",
        "token_id_hash",
        "issued_at_ms",
        "expires_at_ms",
        "nonce",
    )
    missing = [key for key in required if key not in payload]
    if missing:
        raise NativePathLeaseError("Native path grant payload is missing required fields.")
    if _required_int(payload, "version") != 1:
        raise NativePathLeaseError("Native path grant version is unsupported.")
    if payload["operation"] != operation:
        raise NativePathLeaseError("Native path grant operation is invalid.")
    if expected_kind and payload["path_kind"] != expected_kind:
        raise NativePathLeaseError("Native path grant kind is invalid.")
    now_ms = int(time.time() * 1000)
    issued_at_ms = _required_int(payload, "issued_at_ms")
    expires_at_ms = _required_int(payload, "expires_at_ms")
    if issued_at_ms >= expires_at_ms:
        raise NativePathLeaseError("Native path grant timestamps are inconsistent.")
    if expires_at_ms <= now_ms:
        raise NativePathLeaseError("Native path grant has expired.")
    if issued_at_ms > now_ms + 30_000:
        raise NativePathLeaseError("Native path grant issue time is invalid.")
    for key in ("canonical_path", "nonce", "token_id_hash", "display_label"):
        raw = payload.get(key)
        if raw is None:
            continue
        if "\x00" in str(raw):
            raise NativePathLeaseError("Native path grant contains invalid characters.")


def _validate_current_stat(
    grant: NativePathGrant, identity_options: tuple[tuple[int, int], ...]
) -> tuple[int, int] | None:
    try:
        st = os.lstat(grant.canonical_path)
    except OSError as exc:
        raise NativePathLeaseError("Native path is no longer accessible.") from exc
    if _stat_module.S_ISLNK(st.st_mode):
        raise NativePathLeaseError("Native path is no longer a regular file.")
    if grant.path_type == "file":
        if not _stat_module.S_ISREG(st.st_mode):
            raise NativePathLeaseError("Native path is no longer a regular file.")
    elif grant.path_type == "directory":
        if not _stat_module.S_ISDIR(st.st_mode):
            raise NativePathLeaseError("Native path is no longer a directory.")
    else:
        raise NativePathLeaseError("Native path grant has an unsupported path type.")

    if grant.size_bytes is not None and st.st_size != grant.size_bytes:
        raise NativePathLeaseError("Native path changed after it was selected.")
    current_modified_ms = int(st.st_mtime_ns // 1_000_000)
    if grant.modified_ms is not None and current_modified_ms != grant.modified_ms:
        raise NativePathLeaseError("Native path changed after it was selected.")
    if grant.path_kind == "document-folder" and not identity_options:
        raise NativePathLeaseError("Native path grant is missing its folder identity.")
    current_identity = (st.st_dev, st.st_ino)
    expected_identity = _runtime_identity(identity_options)
    if expected_identity is not None and current_identity != expected_identity:
        raise NativePathLeaseError("Native path changed after it was selected.")
    return current_identity if expected_identity is not None else None


def _consume_nonce(nonce: str, expires_at_ms: int) -> None:
    now_ms = int(time.time() * 1000)
    with _REPLAY_LOCK:
        for key, expiry in list(_USED_NONCES.items()):
            if expiry <= now_ms:
                _USED_NONCES.pop(key, None)
        if nonce in _USED_NONCES:
            raise NativePathLeaseError("Native path grant was already used.")
        _USED_NONCES[nonce] = expires_at_ms


def _remember_native_path_for_redaction(path: str, display_label: str) -> None:
    with _REDACTION_LOCK:
        _NATIVE_PATH_LABELS[path] = display_label
        if len(_NATIVE_PATH_LABELS) > _MAX_NATIVE_PATH_LABELS:
            excess = len(_NATIVE_PATH_LABELS) - _MAX_NATIVE_PATH_LABELS
            for stale_path in list(_NATIVE_PATH_LABELS.keys())[:excess]:
                _NATIVE_PATH_LABELS.pop(stale_path, None)
        if path in _NATIVE_PATH_REDACTIONS:
            return
        _NATIVE_PATH_REDACTIONS.append(path)
        del _NATIVE_PATH_REDACTIONS[:-_MAX_NATIVE_PATH_REDACTIONS]


_WSL_SHARE_HOSTS = frozenset({"wsl$", "wsl.localhost"})
_WSL_VIRTUAL_FS_DIRS = frozenset({"dev", "proc", "sys"})


def _share_after_name(text: str) -> tuple[bool, str, str, str] | None:
    """Mirrors unc_share_split in native_path_policy.rs."""
    normalized = text.replace("/", "\\").lower()
    verbatim = normalized.startswith("\\\\?\\")
    if verbatim:
        share = normalized[8:] if normalized.startswith("\\\\?\\unc\\") else ""
    else:
        share = normalized[2:] if normalized.startswith("\\\\") else ""
    server, _, rest = share.partition("\\")
    if server in ("", ".", "?"):
        return None
    name, _, tail = rest.partition("\\")
    if name in ("", ".", ".."):
        return None
    return verbatim, server, name, tail


def _is_share(text: str) -> bool:
    """Mirrors is_unc_text in native_path_policy.rs."""
    return _share_after_name(text) is not None


def _is_wsl_share_parts(verbatim: bool, server: str, name: str) -> bool:
    return server in _WSL_SHARE_HOSTS and (verbatim or bool(name.rstrip(". ")))


def _is_wsl_share(text: str) -> bool:
    """Mirrors is_wsl_share_text in native_path_policy.rs."""
    parsed = _share_after_name(text)
    return parsed is not None and _is_wsl_share_parts(parsed[0], parsed[1], parsed[2])


def _wsl_share_subpath(text: str) -> list[str] | None:
    """Mirrors wsl_share_subpath in native_path_policy.rs."""
    parsed = _share_after_name(text)
    if parsed is None or not _is_wsl_share_parts(parsed[0], parsed[1], parsed[2]):
        return None
    verbatim, _, _, tail = parsed
    subpath: list[str] = []
    for segment in tail.split("\\"):
        if segment in ("", "."):
            continue
        if segment == "..":
            if subpath:
                subpath.pop()
            continue
        clean = segment if verbatim else segment.rstrip(". ")
        if clean:
            subpath.append(clean)
    return subpath


def _is_wsl_virtual_fs(text: str) -> bool:
    subpath = _wsl_share_subpath(text)
    return bool(subpath) and subpath[0] in _WSL_VIRTUAL_FS_DIRS


def _reject_network_or_device_path(
    path: Path,
    *,
    allow_share: bool = False,
    allow_wsl_share: bool = False,
) -> None:
    text = str(path)
    if os.name == "nt":
        if allow_wsl_share and _is_wsl_share(text):
            if _is_wsl_virtual_fs(text):
                raise NativePathLeaseError("Device and virtual filesystem paths are not supported.")
        elif not (allow_share and _is_share(text)):
            normalized = text.replace("/", "\\").lower()
            if normalized.startswith("\\\\?\\"):
                rest = normalized[4:]
                is_local_drive = len(rest) >= 3 and rest[0].isalpha() and rest[1:3] == ":\\"
                if not is_local_drive:
                    raise NativePathLeaseError("Network paths are not supported for native grants.")
            elif normalized.startswith("\\\\"):
                raise NativePathLeaseError("Network paths are not supported for native grants.")
    if os.name != "nt":
        for root in ("/dev", "/proc", "/sys"):
            if path.is_relative_to(root):
                raise NativePathLeaseError("Device and virtual filesystem paths are not supported.")
    if "\x00" in text:
        raise NativePathLeaseError("Native path contains invalid characters.")


def _b64decode(value: str) -> bytes:
    try:
        padding = "=" * (-len(value) % 4)
        return base64.urlsafe_b64decode((value + padding).encode("ascii"))
    except (UnicodeEncodeError, binascii.Error, ValueError) as exc:
        raise NativePathLeaseError("Native path grant has an invalid format.") from exc


def _same_native_path(resolved: Path, signed: Path) -> bool:
    try:
        return resolved.samefile(signed)
    except OSError:
        return os.path.normcase(str(resolved)) == os.path.normcase(str(signed))


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise NativePathLeaseError("Native path grant payload is invalid.") from exc


def _identity_options(payload: dict[str, Any]) -> tuple[tuple[int, int], ...]:
    devices = _optional_identities(payload.get("device_id"))
    files = _optional_identities(payload.get("file_id"))
    if devices is None and files is None:
        return ()
    if devices is None or files is None or len(devices) != len(files):
        raise NativePathLeaseError("Native path grant payload is invalid.")
    return tuple(zip(devices, files))


def _runtime_identity(identity_options: tuple[tuple[int, int], ...]) -> tuple[int, int] | None:
    if not identity_options:
        return None
    if len(identity_options) == 1:
        return identity_options[0]
    # Rust encodes the legacy Win32 pair first and FILE_ID_INFO second.
    return identity_options[1] if _WINDOWS_STAT_USES_FILE_ID_INFO else identity_options[0]


def _optional_identities(value: Any) -> tuple[int, ...] | None:
    if value is None:
        return None
    if not isinstance(value, str) or value != value.lower():
        raise NativePathLeaseError("Native path grant payload is invalid.")
    parts = value.split(":")
    if not 1 <= len(parts) <= 2 or any(
        not part or any(char not in "0123456789abcdef" for char in part) for part in parts
    ):
        raise NativePathLeaseError("Native path grant payload is invalid.")
    try:
        return tuple(int(part, 16) for part in parts)
    except ValueError as exc:
        raise NativePathLeaseError("Native path grant payload is invalid.") from exc


def _required_int(payload: dict[str, Any], key: str) -> int:
    raw = payload.get(key)
    if raw is None:
        raise NativePathLeaseError("Native path grant payload is missing required fields.")
    try:
        return int(raw)
    except (TypeError, ValueError) as exc:
        raise NativePathLeaseError("Native path grant payload is invalid.") from exc
