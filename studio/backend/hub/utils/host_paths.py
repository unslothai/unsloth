# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import hmac
import os
import re
import secrets
import threading
import time
from collections import OrderedDict
from contextvars import ContextVar
from functools import lru_cache
from hashlib import sha256
from typing import Any, Iterable, Mapping, Optional

HOST_PATH_SCALAR_FIELDS = frozenset(
    {
        "cache_path",
        "load_cache_path",
        "hf_cache_dir",
        "models_dir",
        "repo_path",
        "snapshot_path",
        "local_path",
        "model_local_path",
        "dataset_local_path",
        "dataset_path",
        "destination_dir",
        "source_path",
        "destination_path",
        "tensorboard_dir",
        "docker_ephemeral_home",
        "docker_ephemeral_skills",
    }
)

# Referenced, not blanked: a blank snapshot pin makes resume fetch newer weights.
HOST_PATH_HANDLE_FIELDS = frozenset(
    {
        "output_dir",
        "checkpoint_path",
        "resume_from_checkpoint",
        "model_snapshot_path",
        "dataset_snapshot_path",
    }
)

HOST_PATH_TEXT_FIELDS = frozenset(
    {
        "error_message",
        "error",
        "detail",
        "message",
        "transformer_quant_backend_reason",
        "sd_cpp_cudnn_reason",
    }
)

HOST_PATH_TEXT_LIST_FIELDS = frozenset({"warnings", "errors", "details_lines"})

HOST_PATH_LIST_FIELDS = frozenset(
    {
        "exact_paths",
        "lmstudio_dirs",
        "ollama_dirs",
        "hermes_dirs",
        "scanned_dirs",
        "unread_folders",
        "output_dirs",
        "dataset_paths",
        "docker_ephemeral_projects",
        "docker_model_volumes",
    }
)

# Referenced per entry: emptying these lists would leave a resumable checkpoint with no dataset.
HOST_PATH_HANDLE_LIST_FIELDS = frozenset({"local_datasets", "local_eval_datasets"})

# "path" is a repo id outside inventory objects, so never redact it by name alone.
HOST_PATH_AMBIGUOUS_FIELD = "path"

HOST_PATH_CONDITIONAL_FIELD = "base_model"
HOST_PATH_CONDITIONAL_SOURCE_FIELD = "base_model_source"
HOST_PATH_CONDITIONAL_SOURCE_LOCAL = "local"


def _conditional_path_is_local(payload: Mapping) -> bool:
    return payload.get(HOST_PATH_CONDITIONAL_SOURCE_FIELD) == HOST_PATH_CONDITIONAL_SOURCE_LOCAL


HOST_PATH_IDENTITY_FIELDS = (
    "id",
    "load_id",
    "repo_id",
    "model_name",
    "active_model",
    "model_identifier",
    "dataset_name",
    "base_repo",
)
HOST_PATH_IDENTITY_LIST_FIELDS = ("loaded", "loading", "serving", "serving_checkpoints")
HOST_PATH_ROW_IDENTITY_FIELDS = ("id", "load_id")
HOST_PATH_ENCODED_IDENTITY_FIELD = "inventory_id"
HOST_PATH_ROW_SOURCE_FIELD = "source"
# hf_cache is absent: its rows are named by repo id.
HOST_PATH_LOCAL_SOURCES = frozenset(
    {"models_dir", "lmstudio", "omlx", "ollama", "hermes", "custom", "unsloth"}
)


def _row_identity_is_a_path(payload: Mapping) -> bool:
    return payload.get(HOST_PATH_ROW_SOURCE_FIELD) in HOST_PATH_LOCAL_SOURCES


def _identity_value_is_a_path(value: Any) -> bool:
    return isinstance(value, str) and bool(value) and _looks_absolute(value)


def _referenced_identity(value: Any) -> Any:
    if not isinstance(value, str) or not value:
        return value
    return cache_reference(value) or ""


def _referenced_inventory_id(value: Any) -> Any:
    if not isinstance(value, str) or not value:
        return value
    parts = value.split(":")
    if len(parts) < 3:
        return _referenced_identity(value)
    parts[2] = (cache_reference(parts[2]) or "").removeprefix(_REFERENCE_PREFIX)
    return ":".join(parts)


CACHE_REFERENCE_FIELD = "cache_ref"

_REFERENCE_PREFIX = "ref:"

# Per-process key, so refs cannot be brute-forced from guessed home directories.
_REFERENCE_KEY = secrets.token_bytes(32)


def host_paths_visible(via_api_key: Any) -> bool:
    """Non-bool means an in-process call, where Depends is unresolved and truthy."""
    if not isinstance(via_api_key, bool):
        return True
    return not via_api_key


_REFERENCE_LIMIT = 8192
# Evict by age: count-based eviction drops refs of the response being built.
_REFERENCE_PIN_SECONDS = 120.0
_REFERENCE_CEILING = 65536
_reference_paths: "OrderedDict[str, tuple[str, float]]" = OrderedDict()
_reference_lock = threading.Lock()


def cache_reference(value: Any) -> Optional[str]:
    text = _as_text(value)
    if not text:
        return None
    digest = hmac.new(_REFERENCE_KEY, os.fsencode(text), sha256).hexdigest()
    reference = f"{_REFERENCE_PREFIX}{digest[:32]}"
    now = time.monotonic()
    with _reference_lock:
        _reference_paths[reference] = (text, now)
        _reference_paths.move_to_end(reference)
        while len(_reference_paths) > _REFERENCE_LIMIT:
            oldest, (_path, issued) = next(iter(_reference_paths.items()))
            if (
                now - issued < _REFERENCE_PIN_SECONDS
                and len(_reference_paths) <= _REFERENCE_CEILING
            ):
                break
            _reference_paths.pop(oldest, None)
    return reference


_request_handles: "ContextVar[Optional[dict[str, str]]]" = ContextVar(
    "unsloth_request_inventory_handles", default = None
)


def note_resolved_handle(handle: str, path: str) -> None:
    if not isinstance(handle, str) or not isinstance(path, str) or not handle or not path:
        return
    if handle == path:
        return
    known = _request_handles.get()
    if known is None:
        known = {}
        _request_handles.set(known)
    known[path] = handle


def restore_inventory_handles(payload: Any) -> Any:
    """Substring swap: the path also appears in labels and error details."""
    known = _request_handles.get()
    if not known:
        return payload
    return _restore(payload, known)


# Exact types only: a subclass may carry model_dump or be a Mapping.
_REDACT_PASSTHROUGH_TYPES = frozenset({type(None), bool, int, float, str})
# str is absent: _restore rewrites handles inside text.
_RESTORE_PASSTHROUGH_TYPES = frozenset({type(None), bool, int, float})


def _restore(payload: Any, known: "dict[str, str]") -> Any:
    if type(payload) in _RESTORE_PASSTHROUGH_TYPES:
        return payload
    dumped = _dump_model(payload)
    if dumped is not None:
        return _restore(dumped, known)
    if isinstance(payload, Mapping):
        return {key: _restore(value, known) for key, value in payload.items()}
    if isinstance(payload, (list, tuple)):
        restored = [
            item if type(item) in _RESTORE_PASSTHROUGH_TYPES else _restore(item, known)
            for item in payload
        ]
        if not isinstance(payload, tuple):
            return restored
        # Check _fields: try-splatting would explode a plain ('abc',) into chars.
        if hasattr(payload, "_fields"):
            try:
                return type(payload)(*restored)
            except Exception:  # noqa: BLE001 -- a subclass with its own constructor
                return tuple(restored)
        try:
            return type(payload)(restored)
        except Exception:  # noqa: BLE001 -- same
            return tuple(restored)
    if isinstance(payload, str):
        text = payload
        # Longest first, so a prefix path does not claim a longer path's text.
        for path in sorted(known, key = len, reverse = True):
            if path in text:
                text = _swap_at_boundaries(text, path, known[path])
        return text
    return payload


# Match must end at a boundary, or /x/foo-private is half rewritten.
_HANDLE_LEFT_BOUNDARY = r"(?<![\w:/.\\])"
_HANDLE_RIGHT_BOUNDARY = r"(?![^\s\\/\n\":;,=])"


@lru_cache(maxsize = 4096)
def _boundary_pattern(path: str) -> "re.Pattern[str]":
    return re.compile(_HANDLE_LEFT_BOUNDARY + re.escape(path) + _HANDLE_RIGHT_BOUNDARY)


def _swap_at_boundaries(text: str, path: str, handle: str) -> str:
    try:
        pattern = _boundary_pattern(path)
    except Exception:  # noqa: BLE001 -- an uncompilable path must not fail the response
        return text
    return pattern.sub(lambda _match: handle, text)


def resolve_host_path_reference(value: Any) -> Optional[str]:
    """Not an authorization decision: callers still apply the checks a named path gets."""
    text = _as_text(value)
    if not text or not text.startswith(_REFERENCE_PREFIX):
        return None
    with _reference_lock:
        entry = _reference_paths.get(text)
    return entry[0] if entry else None


def redact_host_paths(
    payload: Any,
    *,
    via_api_key: bool,
    echo: Iterable[Any] = (),
) -> Any:
    if host_paths_visible(via_api_key):
        return payload
    return _redact(payload, redact_ambiguous_path = False, echo = _echo_set(echo))


def redact_inventory_host_paths(
    payload: Any,
    *,
    via_api_key: bool,
    echo: Iterable[Any] = (),
) -> Any:
    if host_paths_visible(via_api_key):
        return payload
    return _redact(payload, redact_ambiguous_path = True, echo = _echo_set(echo))


def _echo_set(echo: Iterable[Any]) -> frozenset:
    return frozenset(text for text in (_as_text(value) for value in echo) if text)


def response_leaks_host_path(
    payload: Any,
    roots: Iterable[Any] = (),
    *,
    ignore: Iterable[str] = (),
) -> Optional[str]:
    needles = [text for text in (_as_text(root) for root in roots) if text]
    return _find_leak(payload, needles, ambiguous_is_path = True, ignore = frozenset(ignore))


def _echoed(value: Any, echo: frozenset) -> bool:
    """Never echo a caller-named path as a ref: a stable HMAC is a confirmation oracle."""
    text = _as_text(value)
    return bool(text) and text in echo


def _redact(
    payload: Any,
    *,
    redact_ambiguous_path: bool,
    echo: frozenset = frozenset(),
) -> Any:
    if type(payload) in _REDACT_PASSTHROUGH_TYPES:
        return payload
    dumped = _dump_model(payload)
    if dumped is not None:
        return _redact(dumped, redact_ambiguous_path = redact_ambiguous_path, echo = echo)
    if isinstance(payload, Mapping):
        out: dict[Any, Any] = {}
        reference: Optional[str] = None
        # Read before the walk: the deciding sibling may come later.
        base_model_is_local = _conditional_path_is_local(payload)
        identity_is_a_path = redact_ambiguous_path and _row_identity_is_a_path(payload)
        for key, value in payload.items():
            if key in HOST_PATH_IDENTITY_FIELDS and (
                (identity_is_a_path and key in HOST_PATH_ROW_IDENTITY_FIELDS)
                or _identity_value_is_a_path(value)
            ):
                out[key] = value if _echoed(value, echo) else _referenced_identity(value)
                continue
            if key in HOST_PATH_IDENTITY_LIST_FIELDS and isinstance(value, (list, tuple)):
                out[key] = [
                    _referenced_identity(item)
                    if _identity_value_is_a_path(item) and not _echoed(item, echo)
                    else item
                    for item in value
                ]
                continue
            if identity_is_a_path and key == HOST_PATH_ENCODED_IDENTITY_FIELD:
                out[key] = value if _echoed(value, echo) else _referenced_inventory_id(value)
                continue
            if (
                key == HOST_PATH_CONDITIONAL_FIELD
                and not base_model_is_local
                and _identity_value_is_a_path(value)
            ):
                out[key] = value if _echoed(value, echo) else _referenced_identity(value)
                continue
            if key in HOST_PATH_HANDLE_FIELDS:
                out[key] = (
                    _referenced_identity(value)
                    if _identity_value_is_a_path(value) and not _echoed(value, echo)
                    else value
                )
                continue
            if (
                key in HOST_PATH_SCALAR_FIELDS
                or (redact_ambiguous_path and key == HOST_PATH_AMBIGUOUS_FIELD)
                or (base_model_is_local and key == HOST_PATH_CONDITIONAL_FIELD)
            ):
                # Only the row-level cache dir: one per scan root is layout again.
                if (
                    key in {"cache_path", "repo_path"}
                    and reference is None
                    and not _echoed(value, echo)
                ):
                    reference = cache_reference(value)
                out[key] = None if value is None else ""
                continue
            if key in HOST_PATH_HANDLE_LIST_FIELDS and isinstance(value, (list, tuple)):
                out[key] = [
                    _referenced_identity(item)
                    if _identity_value_is_a_path(item) and not _echoed(item, echo)
                    else item
                    for item in value
                ]
                continue
            if key in HOST_PATH_LIST_FIELDS:
                out[key] = []
                continue
            if key in HOST_PATH_TEXT_FIELDS and isinstance(value, str):
                out[key] = redact_paths_in_text(value)
                continue
            if key in HOST_PATH_TEXT_LIST_FIELDS and isinstance(value, (list, tuple)):
                out[key] = [
                    redact_paths_in_text(item)
                    if isinstance(item, str)
                    else _redact(item, redact_ambiguous_path = redact_ambiguous_path, echo = echo)
                    for item in value
                ]
                continue
            out[key] = _redact(value, redact_ambiguous_path = redact_ambiguous_path, echo = echo)
        # After the walk, or the dump's None would overwrite the reference.
        if reference is not None and not out.get(CACHE_REFERENCE_FIELD):
            out[CACHE_REFERENCE_FIELD] = reference
        return out
    if isinstance(payload, (list, tuple)):
        redacted = [
            item
            if type(item) in _REDACT_PASSTHROUGH_TYPES
            else _redact(item, redact_ambiguous_path = redact_ambiguous_path, echo = echo)
            for item in payload
        ]
        if not isinstance(payload, tuple):
            return redacted
        if hasattr(payload, "_fields"):
            try:
                return type(payload)(*redacted)
            except Exception:
                return tuple(redacted)
        return type(payload)(redacted)
    return payload


def _find_leak(
    payload: Any,
    needles: list[str],
    *,
    ambiguous_is_path: bool,
    ignore: frozenset[str] = frozenset(),
) -> Optional[str]:
    dumped = _dump_model(payload)
    if dumped is not None:
        return _find_leak(dumped, needles, ambiguous_is_path = ambiguous_is_path, ignore = ignore)
    if isinstance(payload, Mapping):
        base_model_is_local = _conditional_path_is_local(payload)
        for key, value in payload.items():
            if key in ignore:
                continue
            text = _as_text(value)
            is_path_field = (
                key in HOST_PATH_SCALAR_FIELDS
                or key in HOST_PATH_HANDLE_FIELDS
                or (ambiguous_is_path and key == HOST_PATH_AMBIGUOUS_FIELD)
                or (base_model_is_local and key == HOST_PATH_CONDITIONAL_FIELD)
            )
            if is_path_field and text and _looks_absolute(text):
                return f"{key}={text}"
            if key in HOST_PATH_IDENTITY_FIELDS and _identity_value_is_a_path(text):
                return f"{key}={text}"
            if (key in HOST_PATH_LIST_FIELDS or key in HOST_PATH_HANDLE_LIST_FIELDS) and isinstance(
                value, (list, tuple)
            ):
                for item in value:
                    item_text = _as_text(item)
                    if item_text and _looks_absolute(item_text):
                        return f"{key}[]={item_text}"
            if text and any(needle in text for needle in needles):
                return f"{key}={text}"
            found = _find_leak(value, needles, ambiguous_is_path = ambiguous_is_path, ignore = ignore)
            if found is not None:
                return found
        return None
    if isinstance(payload, (list, tuple)):
        for item in payload:
            found = _find_leak(item, needles, ambiguous_is_path = ambiguous_is_path, ignore = ignore)
            if found is not None:
                return found
        return None
    text = _as_text(payload)
    if text and any(needle in text for needle in needles):
        return text
    return None


def short_path_for_log(value: Any) -> str:
    text = _as_text(value)
    if not text:
        return ""
    if not _is_absolute_for_log(text):
        return text
    parts = [part for part in text.replace("\\", "/").split("/") if part]
    if len(parts) <= 2:
        return text
    return ".../" + "/".join(parts[-2:])


def _is_absolute_for_log(text: str) -> bool:
    return bool(text.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:[\\/]", text))


_PATH_COMPONENT = r"[^\s\\/\n\":;,=](?:[^\\/\n\":;,=]*[^\s\\/\n\":;,=])?"

_ABSOLUTE_PATH_RE = re.compile(
    # Lookbehind keeps URLs and ratios like 3/4 intact.
    r"(?<![\w:/.])(?:\\\\[^\\/\s]+[\\/]|[A-Za-z]:[\\/]|/)"
    r"(?:" + _PATH_COMPONENT + r"[\\/])*" + _PATH_COMPONENT
)


_FILE_URI_RE = re.compile(
    r"(?<![\w.-])(?:file|filesystem):/{2,3}(?:localhost)?/?(?:[A-Za-z]:[\\/])?"
    r"(?:" + _PATH_COMPONENT + r"[\\/])*" + _PATH_COMPONENT
)


# Keep the leading slash, or short_path_for_log returns the path whole.
_FILE_URI_PREFIX_RE = re.compile(r"^(?:file|filesystem)://(?:localhost)?")


def scrub_paths(text: Any) -> str:
    """Not a security control: the log is local."""
    message = text if isinstance(text, str) else ("" if text is None else str(text))
    if not message:
        return ""
    # File URIs first: short_path_for_log returns a whole file: URI unshortened.
    message = _FILE_URI_RE.sub(
        lambda match: short_path_for_log(_FILE_URI_PREFIX_RE.sub("", match.group(0))), message
    )
    return _ABSOLUTE_PATH_RE.sub(lambda match: short_path_for_log(match.group(0)), message)


_REDACTED_PATH = "<path>"

# Terminator set must match _PATH_COMPONENT's, '=' included.
_REDACTED_TAIL_TEXT = r"[^\s\\/\":;,=][^\\/\":;,=]*"
_REDACTED_TAIL_RE = re.compile(
    re.escape(_REDACTED_PATH)
    + r"(?:(?:[:;,=][ ]?"
    + _REDACTED_TAIL_TEXT
    + r")+"
    + r"(?:[\\/]"
    + _REDACTED_TAIL_TEXT
    + r")+)+"
)


def redact_paths_in_text(text: Any) -> str:
    """Paths are removed entirely: even a shortened tail reveals layout."""
    message = text if isinstance(text, str) else ("" if text is None else str(text))
    if not message:
        return ""
    message = _FILE_URI_RE.sub(_REDACTED_PATH, message)
    return _REDACTED_TAIL_RE.sub(_REDACTED_PATH, _ABSOLUTE_PATH_RE.sub(_REDACTED_PATH, message))


def redact_inventory_error_detail(detail: Any, *, via_api_key: bool) -> Any:
    if host_paths_visible(via_api_key):
        return detail
    if isinstance(detail, str):
        return redact_paths_in_text(detail)
    if isinstance(detail, Mapping):
        return {
            key: redact_inventory_error_detail(value, via_api_key = via_api_key)
            for key, value in detail.items()
        }
    if isinstance(detail, (list, tuple)):
        redacted = [
            redact_inventory_error_detail(value, via_api_key = via_api_key) for value in detail
        ]
        if not isinstance(detail, tuple):
            return redacted
        if hasattr(detail, "_fields"):
            try:
                return type(detail)(*redacted)
            except Exception:  # noqa: BLE001 -- a subclass with its own constructor
                return tuple(redacted)
        try:
            return type(detail)(redacted)
        except Exception:  # noqa: BLE001 -- same
            return tuple(redacted)
    return detail


def redact_load_progress(progress: Any, *, via_api_key: bool) -> Any:
    if not isinstance(progress, Mapping):
        return progress
    if host_paths_visible(via_api_key) or not progress.get("error"):
        return dict(progress)
    return {**progress, "error": redact_paths_in_text(progress["error"])}


def raised_inventory_detail(detail: Any, *, via_api_key: bool) -> Any:
    """Raised payloads skip route wrappers: restore handles first, then redact."""
    return redact_inventory_error_detail(restore_inventory_handles(detail), via_api_key = via_api_key)


def _dump_model(payload: Any) -> Optional[dict]:
    dump = getattr(payload, "model_dump", None)
    if dump is None or isinstance(payload, type) or isinstance(payload, Mapping):
        return None
    try:
        dumped = dump()
    except Exception:
        return None
    return dumped if isinstance(dumped, dict) else None


def _looks_absolute(text: str) -> bool:
    if text.startswith(_REFERENCE_PREFIX):
        return False
    if text.startswith("/") or text.startswith("\\\\"):
        return True
    return len(text) > 2 and text[1] == ":" and text[2] in "\\/"


def _as_text(value: Any) -> str:
    if value is None or isinstance(value, bool):
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    return ""
