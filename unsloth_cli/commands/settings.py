# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Export and import Unsloth Studio settings across installations."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import ipaddress
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import sys
import tempfile
from typing import Any, Callable, Mapping, Optional
from urllib.parse import urlsplit

import typer

SCHEMA_VERSION = 1

# Portable Studio settings stored in `app_settings` that travel cleanly across machines.
PORTABLE_SETTING_KEYS: frozenset[str] = frozenset(
    {
        # Chat, memory, and UI preferences
        "chat_memory_enabled",
        "learned_memory_enabled",
        "chat_show_model_disclaimer",
        "include_current_date_in_prompt",
        "personalization",
        "client_preferences",
        "chat_image_swap",
        "chat_image_swap_model",
        # Computer use preferences
        "computer_use_enabled",
        "computer_use_coordinates",
        "computer_use_allowed_apps",
        "computer_use_blocked_apps",
        # Transfer, upload, and sandbox limits
        "download_speed_limit_mbps",
        "download_transport_mode",
        "first_token_timeout_minutes",
        "max_upload_size_mb",
        "tool_result_max_chars",
        "sandbox_file_size_limit_mb",
        "sandbox_memory_limit_gb",
        # RAG embedding model selection (non-device)
        "rag_embedding_model",
        "rag_embedding_gguf_repo",
        "rag_embedding_backend",
        "rag_embedding_resolution",
        "rag_embedding_pinned",
        # Hub source and mirror endpoints
        "hub_hf_endpoint",
        "hub_datasets_server_follows_endpoint",
        "hub_source",
        # API / MCP / sharing behavior (non-secret policy flags)
        "keyless_api_access_scope",
        "keyless_api_access_tools",
        "managed_private_provider_urls_allowed",
        "studio_mcp_enabled",
        "studio_mcp_disabled_tools",
        "preview_public_sharing_enabled",
        # Model defaults, pins, aliases, and runtime lifecycle policies
        "model_picker_pinned",
        "model_picker_pinned_connected",
        "model_sampling_defaults",
        "openai_api_model_aliases",
        "openai_api_auto_switch_model",
        "openai_api_auto_download_model",
        "openai_api_auto_unload_idle_seconds",
        "openai_api_auto_unload_keep_kv",
        "openai_api_auto_unload_api_only",
        "openai_api_auto_switch_overrides",
        "media_api_auto_switch_model",
        "media_auto_unload_idle_seconds",
        # SystemOne and helper model configuration (non-device)
        "systemone_enabled",
        "systemone_model",
        "systemone_backend",
        "systemone_native_ctx",
        "systemone_connection_modalities",
        "helper_model_preload_on_startup",
        "ml_library_warmup_features",
        "keep_multiple_models_loaded",
        "multi_model_mode",
    }
)

# Machine-specific Studio settings (paths, hardware/device affinity, LAN bindings, OS grants).
# Exported in a dedicated `machine_specific` section and skipped by default on import unless
# `--include-machine` is passed.
MACHINE_SPECIFIC_SETTING_KEYS: frozenset[str] = frozenset(
    {
        # Local filesystem paths & caches
        "hugging_face_cache_home",
        "hugging_face_cache_history",
        "hugging_face_download_homes",
        "projects_home",
        "projects_home_history",
        "trusted_tool_folders",
        "custom_llama_cpp_path",
        # Hardware, VRAM, and compute device choices
        "vram_budget_fraction",
        "model_memory_keep_resident",
        "model_memory_no_ram_reserve",
        "rag_embedding_device",
        "stt_device",
        "systemone_device",
        "developer_mode_video_cpu",
        # Network / LAN / remote exposure bindings
        "lan_access_auto_start",
        "lan_access_port",
        "lan_access_addresses",
        "remote_access_auto_start",
        # Host OS filesystem permission grants
        "mxc_allow_dacl_fallback",
        "mxc_persistent_read_grants",
    }
)

# Keys strictly excluded from export and rejected on import (secrets, auth metadata, ephemeral/UI state).
EXCLUDED_SETTING_KEYS: frozenset[str] = frozenset(
    {
        # Secrets, signing keys, and credential metadata
        "studio_identity_secret",
        "credential_encryption_key_v1",
        "preview_link_secret",
        "desktop_secret_hash",
        "desktop_secret_created_at",
        "hub_hf_credential_identities_seen",
        "hub_repos_fetched_with_a_request_token",
        "keyless_api_admitted",
        # Ephemeral, per-thread, history, or local-asset references
        "translate_history",
        "pinnedChatIds",
        "sidebarSections",
        "last_local_model_load",
        "sd_cpp_accelerator_runtime_failures",
        "xet_notice_shown_count",
        "igpu_carveout_notice_dismissed_at_gb",
        "onboarding",
        "chat_background",
        "ragSource",
        "forgetInferenceParamsByModel",
        "editCustomPresets",
    }
)

EXCLUDED_SETTING_PREFIXES: tuple[str, ...] = (
    "last_local_model_load:",
    "memory_disabled:",
)

# Defense-in-depth key and value patterns to prevent secret leakage even inside nested dicts.
_CAMEL_BOUNDARY = re.compile(r"([a-z0-9])([A-Z])")

_SECRET_KEY_PATTERN = re.compile(
    r"(?:^|[_\-.])("
    r"secret|token|password|passwd|pwd|credential|credentials|"
    r"api[_\-.]?key|private[_\-.]?key|access[_\-.]?key|auth[_\-.]?key|"
    r"encryption[_\-.]?key|signing[_\-.]?key|client[_\-.]?secret|"
    r"cookie|session[_\-.]?key|bearer|authorization|hash"
    r")(?:$|[_\-.])",
    re.IGNORECASE,
)

# Explicitly non-secret allowlisted setting names that contain words like "token" (e.g. LLM tokens).
_NON_SECRET_KEY_ALLOWLIST: frozenset[str] = frozenset(
    {
        "first_token_timeout_minutes",
        "max_tokens",
        "max_new_tokens",
        "max_completion_tokens",
        "context_tokens",
    }
)

_SECRET_VALUE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bhf_[A-Za-z0-9]{16,}\b"),
    re.compile(r"\bsk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9_\-]{16,}\b"),
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_\-]{25,}\b"),
    re.compile(r"\bxox[baprs]-[0-9A-Za-z\-]{10,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"),
)

_URL_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9+.\-]*://[^\s\"'<>]+")
_HUB_ENDPOINT_FORBIDDEN_CHARS = frozenset(" \t\r\n\f\v;,'\"\\")
_MODEL_ALIAS_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_MODEL_ALIAS_LOAD_SETTING_KEYS = frozenset(
    {"max_seq_length", "kv_cache_dtype", "speculative_type"}
)
_MODEL_ALIAS_MAX_SEQ_LENGTH_CEILING = 1048576
_MODEL_ALIAS_KV_CACHE_DTYPES = frozenset(
    {"f16", "bf16", "q8_0", "q4_0", "q4_1", "q5_0", "q5_1", "iq4_nl", "f32"}
)
_MODEL_ALIAS_SPECULATIVE_TYPES = frozenset(
    {
        "auto",
        "mtp",
        "dspark",
        "dflash",
        "ngram",
        "mtp+ngram",
        "off",
        "default",
        "draft-mtp",
        "draft-dspark",
        "draft-dflash",
        "ngram-mod",
        "ngram-simple",
        "none",
        "disable",
        "disabled",
    }
)

_APP_SETTINGS_TABLE_DDL = """
CREATE TABLE IF NOT EXISTS app_settings (
    key TEXT NOT NULL PRIMARY KEY,
    value_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
)
"""

settings_app = typer.Typer(
    help = "Export and import Unsloth Studio settings across installations.",
    no_args_is_help = True,
)


class SettingsTransferError(ValueError):
    """Raised when a settings export/import document or operation is invalid."""


@dataclass(frozen = True)
class ExportResult:
    document: dict[str, Any]
    portable_count: int
    machine_count: int
    excluded_keys: list[str] = field(default_factory = list)
    unknown_keys: list[str] = field(default_factory = list)
    scrubbed_keys: list[str] = field(default_factory = list)
    warnings: list[str] = field(default_factory = list)


@dataclass(frozen = True)
class SettingChange:
    key: str
    section: str  # "portable" | "machine_specific"
    action: str  # "add" | "change" | "remove"
    old_value: Any = None
    new_value: Any = None


@dataclass(frozen = True)
class ImportPlan:
    changes: list[SettingChange]
    unchanged_keys: list[str]
    skipped_machine_keys: list[str]
    include_machine: bool
    replace: bool
    db_exists: bool
    db_path: Path

    @property
    def has_changes(self) -> bool:
        return bool(self.changes)

    @property
    def upserts(self) -> dict[str, Any]:
        return {
            change.key: change.new_value
            for change in self.changes
            if change.action in {"add", "change"}
        }

    @property
    def removals(self) -> list[str]:
        return [change.key for change in self.changes if change.action == "remove"]


def resolve_studio_home(studio_home: Optional[Path] = None) -> Path:
    """Resolve the Studio home directory matching `unsloth studio` and backend `storage_roots`."""
    if studio_home is not None:
        return Path(studio_home).expanduser().resolve()
    from unsloth_cli.commands.studio import _resolve_studio_home

    resolved, _ = _resolve_studio_home()
    return resolved


def studio_settings_db_path(studio_home: Path) -> Path:
    return Path(studio_home) / "studio.db"


def is_excluded_key(key: str) -> bool:
    if key in EXCLUDED_SETTING_KEYS:
        return True
    if any(key.startswith(prefix) for prefix in EXCLUDED_SETTING_PREFIXES):
        return True
    return _looks_like_secret_key(key)


def _looks_like_secret_key(key: str) -> bool:
    if key in _NON_SECRET_KEY_ALLOWLIST:
        return False
    if key in PORTABLE_SETTING_KEYS or key in MACHINE_SPECIFIC_SETTING_KEYS:
        return False
    normalized = _CAMEL_BOUNDARY.sub(r"\1_\2", key).lower()
    if normalized in _NON_SECRET_KEY_ALLOWLIST:
        return False
    return bool(_SECRET_KEY_PATTERN.search(normalized))


def _url_has_userinfo(candidate: str) -> bool:
    """Return True if a URL string (or any URL embedded in it) carries userinfo/credentials."""
    for match in _URL_TOKEN_RE.finditer(candidate):
        token = match.group(0)
        try:
            parts = urlsplit(token)
        except ValueError:
            if "@" in token.split("://", 1)[1].split("/", 1)[0]:
                return True
            continue
        if parts.username is not None or parts.password is not None or "@" in parts.netloc:
            return True
    return False


def _looks_like_secret_value(value: str) -> bool:
    if _url_has_userinfo(value):
        return True
    return any(pattern.search(value) for pattern in _SECRET_VALUE_PATTERNS)


def _is_loopback_host(hostname: Optional[str]) -> bool:
    if not hostname:
        return False
    host = hostname.strip("[]").lower()
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _validate_hub_endpoint(raw: Any, *, key: str = "hub_hf_endpoint") -> str:
    """Match Studio's `utils.hf_endpoint.validate_hub_endpoint` rules."""
    if not isinstance(raw, str):
        raise SettingsTransferError(f"Setting '{key}' must be a string.")
    if not raw:
        return ""
    if any(ch in _HUB_ENDPOINT_FORBIDDEN_CHARS for ch in raw) or any(
        ord(ch) < 0x20 or ord(ch) == 0x7F for ch in raw
    ):
        raise SettingsTransferError(
            f"Setting '{key}' contains whitespace, a separator, or a control character."
        )
    value = raw.rstrip("/")
    if not value:
        return ""
    candidate = value if "://" in value else f"https://{value}"
    if not candidate.isascii():
        raise SettingsTransferError(
            f"Setting '{key}' must contain only ASCII characters (use punycode for IDN hosts)."
        )
    try:
        parts = urlsplit(candidate)
    except ValueError as exc:
        raise SettingsTransferError(f"Setting '{key}' is not a valid URL.") from exc
    if parts.scheme not in ("http", "https"):
        raise SettingsTransferError(f"Setting '{key}' must use http or https.")
    if not parts.hostname:
        raise SettingsTransferError(f"Setting '{key}' must include a hostname.")
    if parts.username is not None or parts.password is not None or "@" in parts.netloc:
        raise SettingsTransferError(
            f"Refusing setting '{key}': endpoint URL must not contain embedded credentials/userinfo."
        )
    if parts.query or parts.fragment:
        raise SettingsTransferError(
            f"Setting '{key}' must not include a query string or fragment."
        )
    try:
        _ = parts.port
    except ValueError as exc:
        raise SettingsTransferError(f"Setting '{key}' has an invalid port.") from exc
    if parts.netloc.endswith(":"):
        raise SettingsTransferError(f"Setting '{key}' has an empty port.")
    if "*" in parts.netloc:
        raise SettingsTransferError(f"Setting '{key}' must not contain a wildcard host.")
    if parts.scheme == "http" and not _is_loopback_host(parts.hostname):
        raise SettingsTransferError(
            f"Setting '{key}' cannot use plain http for a non-loopback host."
        )
    return raw


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_strict_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _v_bool(key: str, value: Any) -> None:
    if not isinstance(value, bool):
        raise SettingsTransferError(f"Setting '{key}' must be a boolean (true/false).")


def _v_str(
    *,
    allow_none: bool = False,
    non_empty: bool = False,
    max_length: Optional[int] = None,
) -> Callable[[str, Any], None]:
    def _check(key: str, value: Any) -> None:
        if value is None and allow_none:
            return
        if not isinstance(value, str):
            expected = "a string or null" if allow_none else "a string"
            raise SettingsTransferError(f"Setting '{key}' must be {expected}.")
        if non_empty and not value.strip():
            raise SettingsTransferError(f"Setting '{key}' must be a non-empty string.")
        if max_length is not None and len(value) > max_length:
            raise SettingsTransferError(
                f"Setting '{key}' exceeds maximum length of {max_length} characters."
            )

    return _check


def _v_enum(choices: tuple[str, ...], *, allow_none: bool = False, allow_empty: bool = False) -> Callable[[str, Any], None]:
    allowed = frozenset(choices)

    def _check(key: str, value: Any) -> None:
        if value is None and allow_none:
            return
        if value == "" and allow_empty:
            return
        if not isinstance(value, str) or value not in allowed:
            raise SettingsTransferError(
                f"Setting '{key}' must be one of: {', '.join(choices)}."
            )

    return _check


def _v_int(
    *,
    min_value: Optional[int] = None,
    max_value: Optional[int] = None,
    allow_none: bool = False,
) -> Callable[[str, Any], None]:
    def _check(key: str, value: Any) -> None:
        if value is None and allow_none:
            return
        if not _is_strict_int(value):
            expected = "an integer or null" if allow_none else "an integer"
            raise SettingsTransferError(f"Setting '{key}' must be {expected}.")
        if min_value is not None and value < min_value:
            raise SettingsTransferError(f"Setting '{key}' must be >= {min_value}.")
        if max_value is not None and value > max_value:
            raise SettingsTransferError(f"Setting '{key}' must be <= {max_value}.")

    return _check


def _v_number(
    *,
    min_value: Optional[float] = None,
    max_value: Optional[float] = None,
    allow_none: bool = False,
) -> Callable[[str, Any], None]:
    def _check(key: str, value: Any) -> None:
        if value is None and allow_none:
            return
        if not _is_strict_number(value):
            expected = "a number or null" if allow_none else "a number"
            raise SettingsTransferError(f"Setting '{key}' must be {expected}.")
        if min_value is not None and float(value) < min_value:
            raise SettingsTransferError(f"Setting '{key}' must be >= {min_value}.")
        if max_value is not None and float(value) > max_value:
            raise SettingsTransferError(f"Setting '{key}' must be <= {max_value}.")

    return _check


def _v_str_list(
    *,
    allow_none: bool = False,
    max_items: Optional[int] = None,
    max_item_length: Optional[int] = None,
    non_empty_items: bool = False,
    allowed_items: Optional[frozenset[str]] = None,
) -> Callable[[str, Any], None]:
    def _check(key: str, value: Any) -> None:
        if value is None and allow_none:
            return
        if not isinstance(value, list):
            expected = "a list of strings or null" if allow_none else "a list of strings"
            raise SettingsTransferError(f"Setting '{key}' must be {expected}.")
        if max_items is not None and len(value) > max_items:
            raise SettingsTransferError(
                f"Setting '{key}' has too many entries (max {max_items})."
            )
        for idx, item in enumerate(value):
            if not isinstance(item, str):
                raise SettingsTransferError(
                    f"Setting '{key}[{idx}]' must be a string."
                )
            if non_empty_items and not item.strip():
                raise SettingsTransferError(
                    f"Setting '{key}[{idx}]' must be a non-empty string."
                )
            if max_item_length is not None and len(item) > max_item_length:
                raise SettingsTransferError(
                    f"Setting '{key}[{idx}]' exceeds maximum length of {max_item_length}."
                )
            if allowed_items is not None and item not in allowed_items:
                raise SettingsTransferError(
                    f"Setting '{key}[{idx}]' has unsupported value {item!r}; "
                    f"allowed: {', '.join(sorted(allowed_items))}."
                )

    return _check


def _v_dict(*, allow_none: bool = False, values_must_be_dicts: bool = False) -> Callable[[str, Any], None]:
    def _check(key: str, value: Any) -> None:
        if value is None and allow_none:
            return
        if not isinstance(value, dict):
            expected = "a mapping or null" if allow_none else "a mapping"
            raise SettingsTransferError(f"Setting '{key}' must be {expected}.")
        if values_must_be_dicts:
            for sub_key, sub_val in value.items():
                if not isinstance(sub_val, dict):
                    raise SettingsTransferError(
                        f"Setting '{key}.{sub_key}' must be a mapping."
                    )

    return _check


def _v_model_aliases(key: str, value: Any) -> None:
    if value is None:
        return
    if not isinstance(value, list):
        raise SettingsTransferError(f"Setting '{key}' must be a list of alias mappings.")
    if len(value) > 100:
        raise SettingsTransferError(f"Setting '{key}' exceeds maximum of 100 aliases.")
    seen: set[str] = set()
    entries: list[tuple[str, str]] = []
    for idx, entry in enumerate(value):
        if not isinstance(entry, dict):
            raise SettingsTransferError(f"Setting '{key}[{idx}]' must be a mapping.")
        name = entry.get("name")
        model = entry.get("model")
        if not isinstance(name, str) or not _MODEL_ALIAS_NAME_RE.match(name.strip()):
            raise SettingsTransferError(
                f"Setting '{key}[{idx}].name' must be 1 to 64 letters, digits, '.', '_' or '-'."
            )
        clean_name = name.strip()
        if clean_name.lower() == "default":
            raise SettingsTransferError(
                f"Setting '{key}[{idx}].name' cannot be 'default'."
            )
        if clean_name.lower() in seen:
            raise SettingsTransferError(
                f"Setting '{key}' defines duplicate alias '{clean_name}'."
            )
        seen.add(clean_name.lower())
        if not isinstance(model, str) or not model.strip() or len(model.strip()) > 512:
            raise SettingsTransferError(
                f"Setting '{key}[{idx}].model' must be a non-empty string (max 512 chars)."
            )
        load_settings = entry.get("load_settings")
        if load_settings is not None:
            _validate_alias_load_settings(key, idx, load_settings)
        entries.append((clean_name, model.strip()))
    for alias_name, target_model in entries:
        if target_model.lower() in seen:
            raise SettingsTransferError(
                f"Setting '{key}' alias '{alias_name}' cannot point to another alias."
            )


def _validate_alias_load_settings(key: str, idx: int, load_settings: Any) -> None:
    if not isinstance(load_settings, dict):
        raise SettingsTransferError(
            f"Setting '{key}[{idx}].load_settings' must be a mapping or null."
        )
    unknown_keys = sorted(k for k in load_settings if k not in _MODEL_ALIAS_LOAD_SETTING_KEYS)
    if unknown_keys:
        raise SettingsTransferError(
            f"Setting '{key}[{idx}].load_settings' has unknown key(s): {', '.join(unknown_keys)}."
        )
    max_seq = load_settings.get("max_seq_length")
    if max_seq is not None and (
        not _is_strict_int(max_seq)
        or not (1 <= max_seq <= _MODEL_ALIAS_MAX_SEQ_LENGTH_CEILING)
    ):
        raise SettingsTransferError(
            f"Setting '{key}[{idx}].load_settings.max_seq_length' must be an integer between "
            f"1 and {_MODEL_ALIAS_MAX_SEQ_LENGTH_CEILING}."
        )
    kv_dtype = load_settings.get("kv_cache_dtype")
    if kv_dtype is not None and (
        not isinstance(kv_dtype, str)
        or kv_dtype.strip().lower() not in _MODEL_ALIAS_KV_CACHE_DTYPES
    ):
        raise SettingsTransferError(
            f"Setting '{key}[{idx}].load_settings.kv_cache_dtype' must be one of: "
            + ", ".join(sorted(_MODEL_ALIAS_KV_CACHE_DTYPES))
            + "."
        )
    spec_type = load_settings.get("speculative_type")
    if spec_type is not None and (
        not isinstance(spec_type, str)
        or spec_type.strip().lower() not in _MODEL_ALIAS_SPECULATIVE_TYPES
    ):
        raise SettingsTransferError(
            f"Setting '{key}[{idx}].load_settings.speculative_type' must be a supported GGUF "
            "speculative decoding type."
        )


def _v_lan_access_addresses(key: str, value: Any) -> None:
    if value is None:
        return
    if not isinstance(value, list) or not value:
        raise SettingsTransferError(
            f"Setting '{key}' must be null or a non-empty list of IPv4 addresses."
        )
    if len(value) > 64:
        raise SettingsTransferError(f"Setting '{key}' exceeds maximum of 64 addresses.")
    for idx, item in enumerate(value):
        if not isinstance(item, str):
            raise SettingsTransferError(f"Setting '{key}[{idx}]' must be an IPv4 address string.")
        try:
            parsed = ipaddress.IPv4Address(item.strip())
        except ValueError as exc:
            raise SettingsTransferError(
                f"Setting '{key}[{idx}]' ({item!r}) is not a valid IPv4 address."
            ) from exc
        if (
            parsed.is_loopback
            or parsed.is_link_local
            or parsed.is_multicast
            or parsed.is_unspecified
            or parsed.is_reserved
        ):
            raise SettingsTransferError(
                f"Setting '{key}[{idx}]' ({item!r}) is not a reachable LAN IPv4 address."
            )


def _v_systemone_connection_modalities(key: str, value: Any) -> None:
    if value is None:
        return
    if not isinstance(value, dict):
        raise SettingsTransferError(f"Setting '{key}' must be a mapping or null.")
    if "name" in value and not isinstance(value["name"], str):
        raise SettingsTransferError(f"Setting '{key}.name' must be a string.")
    if "input_modalities" in value:
        modalities = value["input_modalities"]
        if not isinstance(modalities, list) or any(
            not isinstance(m, str) or m not in {"text", "image"} for m in modalities
        ):
            raise SettingsTransferError(
                f"Setting '{key}.input_modalities' must be a list of 'text' and/or 'image'."
            )
        if "text" not in modalities:
            raise SettingsTransferError(
                f"Setting '{key}.input_modalities' must include 'text'."
            )


def _v_hub_endpoint(key: str, value: Any) -> None:
    _validate_hub_endpoint(value, key = key)


_SETTING_VALIDATORS: dict[str, Callable[[str, Any], None]] = {
    # Portable: chat, memory, and UI preferences
    "chat_memory_enabled": _v_bool,
    "learned_memory_enabled": _v_bool,
    "chat_show_model_disclaimer": _v_bool,
    "include_current_date_in_prompt": _v_bool,
    "personalization": _v_dict(),
    "client_preferences": _v_dict(),
    "chat_image_swap": _v_bool,
    "chat_image_swap_model": _v_str(allow_none = True),
    # Portable: computer use preferences
    "computer_use_enabled": _v_bool,
    "computer_use_coordinates": _v_enum(("auto", "pixels", "grid")),
    "computer_use_allowed_apps": _v_str_list(max_items = 100, max_item_length = 80, non_empty_items = True),
    "computer_use_blocked_apps": _v_str_list(max_items = 100, max_item_length = 80, non_empty_items = True),
    # Portable: transfer, upload, and sandbox limits
    "download_speed_limit_mbps": _v_number(min_value = 0.0, allow_none = True),
    "download_transport_mode": _v_enum(("http", "xet", "auto")),
    "first_token_timeout_minutes": _v_int(min_value = 0, max_value = 10080),
    "max_upload_size_mb": _v_int(min_value = 1, max_value = 8192),
    "tool_result_max_chars": _v_int(min_value = 2000, max_value = 200000),
    "sandbox_file_size_limit_mb": _v_int(min_value = 1, max_value = 1024 * 1024),
    "sandbox_memory_limit_gb": _v_int(min_value = 1, max_value = 4096, allow_none = True),
    # Portable: RAG embedding model selection (non-device)
    "rag_embedding_model": _v_str(allow_none = True, max_length = 512),
    "rag_embedding_gguf_repo": _v_str(allow_none = True, max_length = 512),
    "rag_embedding_backend": _v_enum(
        ("llama", "sentence-transformers", "connection"),
        allow_none = True,
        allow_empty = True,
    ),
    "rag_embedding_resolution": _v_dict(allow_none = True),
    "rag_embedding_pinned": _v_str_list(allow_none = True, max_items = 512, non_empty_items = True),
    # Portable: Hub source and mirror endpoints
    "hub_hf_endpoint": _v_hub_endpoint,
    "hub_datasets_server_follows_endpoint": _v_bool,
    "hub_source": _v_enum(("huggingface", "modelscope")),
    # Portable: API / MCP / sharing behavior
    "keyless_api_access_scope": _v_enum(("off", "inference", "full")),
    "keyless_api_access_tools": _v_bool,
    "managed_private_provider_urls_allowed": _v_bool,
    "studio_mcp_enabled": _v_bool,
    "studio_mcp_disabled_tools": _v_str_list(non_empty_items = True),
    "preview_public_sharing_enabled": _v_bool,
    # Portable: model defaults, pins, aliases, and lifecycle policies
    "model_picker_pinned": _v_str_list(allow_none = True, max_items = 512, non_empty_items = True),
    "model_picker_pinned_connected": _v_str_list(allow_none = True, max_items = 512, non_empty_items = True),
    "model_sampling_defaults": _v_dict(values_must_be_dicts = True),
    "openai_api_model_aliases": _v_model_aliases,
    "openai_api_auto_switch_model": _v_bool,
    "openai_api_auto_download_model": _v_bool,
    "openai_api_auto_unload_idle_seconds": _v_int(min_value = 0),
    "openai_api_auto_unload_keep_kv": _v_bool,
    "openai_api_auto_unload_api_only": _v_bool,
    "openai_api_auto_switch_overrides": _v_dict(values_must_be_dicts = True),
    "media_api_auto_switch_model": _v_bool,
    "media_auto_unload_idle_seconds": _v_int(min_value = 0),
    # Portable: SystemOne and helper model configuration
    "systemone_enabled": _v_bool,
    "systemone_model": _v_str(non_empty = True),
    "systemone_backend": _v_enum(("auto", "llama.cpp", "mlx", "pytorch")),
    "systemone_native_ctx": _v_int(min_value = 512, max_value = 65536),
    "systemone_connection_modalities": _v_systemone_connection_modalities,
    "helper_model_preload_on_startup": _v_bool,
    "ml_library_warmup_features": _v_str_list(
        allowed_items = frozenset({"hardware", "text", "datasets", "media", "quantization"})
    ),
    "keep_multiple_models_loaded": _v_bool,
    "multi_model_mode": _v_enum(("off", "fit", "always")),
    # Machine-specific: paths & caches
    "hugging_face_cache_home": _v_str(allow_none = True),
    "hugging_face_cache_history": _v_str_list(max_items = 16),
    "hugging_face_download_homes": _v_str_list(max_items = 64),
    "projects_home": _v_str(allow_none = True),
    "projects_home_history": _v_str_list(),
    "trusted_tool_folders": _v_str_list(max_items = 32),
    "custom_llama_cpp_path": _v_str(allow_none = True, max_length = 32767),
    # Machine-specific: hardware, VRAM, and compute device choices
    "vram_budget_fraction": _v_number(min_value = 0.10, max_value = 1.00, allow_none = True),
    "model_memory_keep_resident": _v_bool,
    "model_memory_no_ram_reserve": _v_bool,
    "rag_embedding_device": _v_enum(("auto", "cpu", "gpu")),
    "stt_device": _v_enum(("auto", "cpu", "gpu")),
    "systemone_device": _v_enum(("cpu", "gpu")),
    "developer_mode_video_cpu": _v_bool,
    # Machine-specific: network / LAN / remote exposure bindings
    "lan_access_auto_start": _v_bool,
    "lan_access_port": _v_int(min_value = 1, max_value = 65535, allow_none = True),
    "lan_access_addresses": _v_lan_access_addresses,
    "remote_access_auto_start": _v_bool,
    # Machine-specific: host OS filesystem permission grants
    "mxc_allow_dacl_fallback": _v_bool,
    "mxc_persistent_read_grants": _v_bool,
}


def validate_setting_value(key: str, value: Any) -> None:
    """Validate that an allowlisted setting's value matches Studio's expected schema."""
    validator = _SETTING_VALIDATORS.get(key)
    if validator is None:
        raise SettingsTransferError(f"No schema validator registered for setting '{key}'.")
    validator(key, value)


def _find_secret_reason(value: Any, *, path: str = "") -> Optional[str]:
    """Return a description if a value contains secret-like keys or token-like strings."""
    if isinstance(value, str):
        if _looks_like_secret_value(value):
            return f"secret/token-like value at '{path or '<root>'}'"
        return None
    if isinstance(value, Mapping):
        for k, v in value.items():
            key_str = str(k)
            nested_path = f"{path}.{key_str}" if path else key_str
            if _looks_like_secret_key(key_str):
                return f"secret-like nested key '{nested_path}'"
            reason = _find_secret_reason(v, path = nested_path)
            if reason is not None:
                return reason
        return None
    if isinstance(value, list):
        for idx, item in enumerate(value):
            nested_path = f"{path}[{idx}]"
            reason = _find_secret_reason(item, path = nested_path)
            if reason is not None:
                return reason
        return None
    return None


def _validate_json_compatible(value: Any, *, path: str) -> Any:
    """Validate and normalize values so they round-trip cleanly through SQLite JSON."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise SettingsTransferError(
                f"Setting '{path}' contains a non-finite float value ({value!r}), which is not supported."
            )
        return value
    if isinstance(value, list):
        return [
            _validate_json_compatible(item, path = f"{path}[{idx}]")
            for idx, item in enumerate(value)
        ]
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for k, v in value.items():
            if not isinstance(k, str):
                raise SettingsTransferError(
                    f"Setting '{path}' has non-string mapping key {k!r}; only string keys are supported."
                )
            out[k] = _validate_json_compatible(v, path = f"{path}.{k}")
        return out
    raise SettingsTransferError(
        f"Setting '{path}' has unsupported value type {type(value).__name__}; expected JSON-compatible values."
    )


def read_studio_settings(studio_home: Path) -> tuple[dict[str, Any], list[str], bool]:
    """Read all rows from `<studio_home>/studio.db`'s `app_settings` table.

    Returns `(settings_dict, warnings, db_exists)`. Never creates `studio.db`.
    """
    db_path = studio_settings_db_path(studio_home)
    if not db_path.is_file():
        return {}, [], False

    warnings: list[str] = []
    settings: dict[str, Any] = {}
    conn = sqlite3.connect(str(db_path), timeout = 5.0)
    try:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 5000")
        table_exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'app_settings'"
        ).fetchone()
        if table_exists is None:
            return {}, [], True
        rows = conn.execute("SELECT key, value_json FROM app_settings ORDER BY key").fetchall()
        for row in rows:
            key = row["key"]
            raw = row["value_json"]
            try:
                settings[key] = json.loads(raw)
            except (TypeError, json.JSONDecodeError) as exc:
                warnings.append(f"Skipped unreadable JSON for setting '{key}': {exc}")
    finally:
        conn.close()
    return settings, warnings, True


def build_export_result(
    raw_settings: Mapping[str, Any],
    *,
    portable_only: bool = False,
    exported_at: Optional[str] = None,
    read_warnings: Optional[list[str]] = None,
) -> ExportResult:
    """Classify and sanitize raw `app_settings` rows into an export document."""
    portable: dict[str, Any] = {}
    machine_specific: dict[str, Any] = {}
    excluded_keys: list[str] = []
    unknown_keys: list[str] = []
    scrubbed_keys: list[str] = []
    warnings: list[str] = list(read_warnings or [])

    for key in sorted(raw_settings):
        value = raw_settings[key]
        if is_excluded_key(key):
            excluded_keys.append(key)
            continue
        if key in PORTABLE_SETTING_KEYS:
            secret_reason = _find_secret_reason(value, path = key)
            if secret_reason is not None:
                scrubbed_keys.append(key)
                warnings.append(f"Excluded '{key}' from export: detected {secret_reason}.")
                continue
            if key == "hub_hf_endpoint":
                try:
                    _validate_hub_endpoint(value, key = key)
                except SettingsTransferError as exc:
                    scrubbed_keys.append(key)
                    warnings.append(f"Excluded '{key}' from export: {exc}")
                    continue
            portable[key] = value
        elif key in MACHINE_SPECIFIC_SETTING_KEYS:
            if portable_only:
                continue
            secret_reason = _find_secret_reason(value, path = key)
            if secret_reason is not None:
                scrubbed_keys.append(key)
                warnings.append(f"Excluded '{key}' from export: detected {secret_reason}.")
                continue
            machine_specific[key] = value
        else:
            unknown_keys.append(key)

    timestamp = exported_at or datetime.now(timezone.utc).isoformat()
    document: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "exported_at": timestamp,
        "portable": portable,
    }
    if not portable_only:
        document["machine_specific"] = machine_specific

    return ExportResult(
        document = document,
        portable_count = len(portable),
        machine_count = len(machine_specific),
        excluded_keys = excluded_keys,
        unknown_keys = unknown_keys,
        scrubbed_keys = scrubbed_keys,
        warnings = warnings,
    )


def serialize_settings_document(document: Mapping[str, Any], *, fmt: str = "yaml") -> str:
    """Serialize an export document to deterministic YAML or JSON."""
    normalized = fmt.strip().lower()
    if normalized == "json":
        return json.dumps(document, indent = 2, sort_keys = True) + "\n"
    if normalized in {"yaml", "yml"}:
        import yaml

        return yaml.safe_dump(
            dict(document),
            sort_keys = True,
            allow_unicode = True,
            default_flow_style = False,
        )
    raise SettingsTransferError(f"Unsupported format {fmt!r}. Expected 'yaml' or 'json'.")


def parse_settings_document(raw_text: str, *, source_name: str = "<input>") -> dict[str, Any]:
    """Parse and strictly validate a YAML or JSON settings document."""
    if not raw_text.strip():
        raise SettingsTransferError(f"Settings file '{source_name}' is empty.")

    stripped = raw_text.lstrip()
    parsed: Any
    if stripped.startswith("{"):
        try:
            parsed = json.loads(raw_text)
        except json.JSONDecodeError as json_exc:
            import yaml

            try:
                parsed = yaml.safe_load(raw_text)
            except yaml.YAMLError as yaml_exc:
                raise SettingsTransferError(
                    f"Failed to parse JSON/YAML from '{source_name}': {json_exc}; {yaml_exc}"
                ) from yaml_exc
    else:
        import yaml

        try:
            parsed = yaml.safe_load(raw_text)
        except yaml.YAMLError as exc:
            raise SettingsTransferError(f"Failed to parse YAML from '{source_name}': {exc}") from exc

    if not isinstance(parsed, Mapping):
        raise SettingsTransferError(
            f"Settings document '{source_name}' must be a mapping at top level."
        )

    allowed_top_keys = {"schema_version", "exported_at", "portable", "machine_specific"}
    unexpected_top = sorted(str(k) for k in parsed if k not in allowed_top_keys)
    if unexpected_top:
        raise SettingsTransferError(
            f"Unsupported top-level key(s) in '{source_name}': {', '.join(unexpected_top)}."
        )

    schema_version = parsed.get("schema_version")
    if isinstance(schema_version, bool) or schema_version != SCHEMA_VERSION:
        raise SettingsTransferError(
            f"Unsupported or missing schema_version {schema_version!r} in '{source_name}' "
            f"(supported: {SCHEMA_VERSION})."
        )

    portable_raw = parsed.get("portable")
    if portable_raw is None:
        portable_raw = {}
    if not isinstance(portable_raw, Mapping):
        raise SettingsTransferError(f"'portable' section in '{source_name}' must be a mapping.")

    machine_raw = parsed.get("machine_specific")
    if machine_raw is None:
        machine_raw = {}
    if not isinstance(machine_raw, Mapping):
        raise SettingsTransferError(
            f"'machine_specific' section in '{source_name}' must be a mapping."
        )

    portable = _validate_section(
        portable_raw,
        section_name = "portable",
        allowed_keys = PORTABLE_SETTING_KEYS,
        other_section_keys = MACHINE_SPECIFIC_SETTING_KEYS,
        other_section_name = "machine_specific",
    )
    machine_specific = _validate_section(
        machine_raw,
        section_name = "machine_specific",
        allowed_keys = MACHINE_SPECIFIC_SETTING_KEYS,
        other_section_keys = PORTABLE_SETTING_KEYS,
        other_section_name = "portable",
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "exported_at": parsed.get("exported_at"),
        "portable": portable,
        "machine_specific": machine_specific,
    }


def _validate_section(
    raw_section: Mapping[Any, Any],
    *,
    section_name: str,
    allowed_keys: frozenset[str],
    other_section_keys: frozenset[str],
    other_section_name: str,
) -> dict[str, Any]:
    validated: dict[str, Any] = {}
    for raw_key, raw_value in raw_section.items():
        if not isinstance(raw_key, str):
            raise SettingsTransferError(
                f"Section '{section_name}' contains non-string setting key {raw_key!r}."
            )
        key = raw_key
        if is_excluded_key(key):
            raise SettingsTransferError(
                f"Refusing to import excluded or secret setting '{key}' in '{section_name}'."
            )
        if key in other_section_keys:
            raise SettingsTransferError(
                f"Setting '{key}' belongs in '{other_section_name}', not '{section_name}'."
            )
        if key not in allowed_keys:
            raise SettingsTransferError(
                f"Unknown setting '{key}' in '{section_name}'."
            )
        clean_value = _validate_json_compatible(raw_value, path = f"{section_name}.{key}")
        secret_reason = _find_secret_reason(clean_value, path = f"{section_name}.{key}")
        if secret_reason is not None:
            raise SettingsTransferError(
                f"Refusing to import setting '{key}': detected {secret_reason}."
            )
        validate_setting_value(key, clean_value)
        validated[key] = clean_value
    return validated


def _values_equal(left: Any, right: Any) -> bool:
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        if left.keys() != right.keys():
            return False
        return all(_values_equal(left[k], right[k]) for k in left)
    if isinstance(left, list):
        if len(left) != len(right):
            return False
        return all(_values_equal(a, b) for a, b in zip(left, right))
    return left == right


def _stdin_is_interactive() -> bool:
    isatty = getattr(sys.stdin, "isatty", None)
    return bool(isatty()) if callable(isatty) else False


def plan_settings_import(
    document: Mapping[str, Any],
    current_settings: Mapping[str, Any],
    *,
    studio_home: Path,
    db_exists: bool,
    include_machine: bool = False,
    replace: bool = False,
) -> ImportPlan:
    """Compute a deterministic diff plan between current Studio settings and an import document."""
    portable = document.get("portable") or {}
    machine_specific = document.get("machine_specific") or {}

    target_entries: dict[str, tuple[str, Any]] = {}
    for key in sorted(portable):
        target_entries[key] = ("portable", portable[key])

    skipped_machine_keys: list[str] = []
    if include_machine:
        for key in sorted(machine_specific):
            target_entries[key] = ("machine_specific", machine_specific[key])
    else:
        skipped_machine_keys = sorted(machine_specific)

    changes: list[SettingChange] = []
    unchanged_keys: list[str] = []

    for key in sorted(target_entries):
        section, new_value = target_entries[key]
        if key not in current_settings:
            changes.append(
                SettingChange(
                    key = key,
                    section = section,
                    action = "add",
                    new_value = new_value,
                )
            )
        elif not _values_equal(current_settings[key], new_value):
            changes.append(
                SettingChange(
                    key = key,
                    section = section,
                    action = "change",
                    old_value = current_settings[key],
                    new_value = new_value,
                )
            )
        else:
            unchanged_keys.append(key)

    if replace:
        managed_keys = (
            PORTABLE_SETTING_KEYS | MACHINE_SPECIFIC_SETTING_KEYS
            if include_machine
            else PORTABLE_SETTING_KEYS
        )
        for key in sorted(current_settings):
            if key in managed_keys and key not in target_entries:
                section = "portable" if key in PORTABLE_SETTING_KEYS else "machine_specific"
                changes.append(
                    SettingChange(
                        key = key,
                        section = section,
                        action = "remove",
                        old_value = current_settings[key],
                    )
                )

    return ImportPlan(
        changes = changes,
        unchanged_keys = unchanged_keys,
        skipped_machine_keys = skipped_machine_keys,
        include_machine = include_machine,
        replace = replace,
        db_exists = db_exists,
        db_path = studio_settings_db_path(studio_home),
    )


def _format_value_preview(value: Any, *, max_len: int = 120) -> str:
    rendered = json.dumps(value, sort_keys = True, ensure_ascii = False)
    if len(rendered) > max_len:
        return rendered[: max_len - 3] + "..."
    return rendered


def format_import_diff(plan: ImportPlan) -> str:
    """Format a human-readable diff preview for an `ImportPlan`."""
    mode = "replace" if plan.replace else "merge"
    scope = "portable + machine-specific" if plan.include_machine else "portable only"
    db_state = "existing" if plan.db_exists else "new install (will create)"

    added = sum(1 for c in plan.changes if c.action == "add")
    changed = sum(1 for c in plan.changes if c.action == "change")
    removed = sum(1 for c in plan.changes if c.action == "remove")

    lines = [
        f"Target Studio DB: {plan.db_path} ({db_state})",
        f"Mode: {mode} ({scope})",
    ]

    if not plan.has_changes:
        lines.append(f"No changes to apply (unchanged: {len(plan.unchanged_keys)}).")
    else:
        lines.append(
            f"Planned changes ({added} added, {changed} changed, {removed} removed, "
            f"{len(plan.unchanged_keys)} unchanged):"
        )
        for change in plan.changes:
            if change.action == "add":
                lines.append(
                    f"  + [{change.section}] {change.key}: {_format_value_preview(change.new_value)}"
                )
            elif change.action == "change":
                lines.append(
                    f"  ~ [{change.section}] {change.key}: "
                    f"{_format_value_preview(change.old_value)} -> "
                    f"{_format_value_preview(change.new_value)}"
                )
            elif change.action == "remove":
                lines.append(
                    f"  - [{change.section}] {change.key}: {_format_value_preview(change.old_value)}"
                )

    if plan.skipped_machine_keys:
        lines.append(
            f"Skipped machine-specific settings ({len(plan.skipped_machine_keys)}): "
            + ", ".join(plan.skipped_machine_keys)
        )
        lines.append(
            "Re-run with --include-machine to also import machine-specific settings."
        )

    return "\n".join(lines)


def apply_settings_import(studio_home: Path, plan: ImportPlan) -> dict[str, int]:
    """Atomically apply an `ImportPlan` to `<studio_home>/studio.db`."""
    upserts = plan.upserts
    removals = plan.removals
    added = sum(1 for c in plan.changes if c.action == "add")
    changed = sum(1 for c in plan.changes if c.action == "change")
    removed = len(removals)

    if not plan.has_changes:
        return {"added": 0, "changed": 0, "removed": 0}

    studio_home = Path(studio_home)
    studio_home.mkdir(parents = True, exist_ok = True)
    db_path = studio_settings_db_path(studio_home)

    conn = sqlite3.connect(str(db_path), timeout = 5.0, isolation_level = None)
    try:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA busy_timeout = 5000")
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(_APP_SETTINGS_TABLE_DDL)

        now = datetime.now(timezone.utc).isoformat()
        if upserts:
            conn.executemany(
                """
                INSERT INTO app_settings (key, value_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value_json = excluded.value_json,
                    updated_at = excluded.updated_at
                """,
                [(key, json.dumps(value), now) for key, value in upserts.items()],
            )
        if removals:
            conn.executemany(
                "DELETE FROM app_settings WHERE key = ?",
                [(key,) for key in removals],
            )
        conn.execute("COMMIT")
    except Exception:
        try:
            conn.execute("ROLLBACK")
        except sqlite3.Error:
            pass
        raise
    finally:
        conn.close()

    return {"added": added, "changed": changed, "removed": removed}


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents = True, exist_ok = True)
    fd, tmp_name = tempfile.mkstemp(prefix = f".{path.name}.", suffix = ".tmp", dir = str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding = "utf-8") as handle:
            handle.write(text)
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok = True)
        except OSError:
            pass
        raise


def _infer_export_format(output: Optional[Path], explicit_format: Optional[str]) -> str:
    if explicit_format is not None:
        normalized = explicit_format.strip().lower()
        if normalized in {"yaml", "yml"}:
            return "yaml"
        if normalized == "json":
            return "json"
        raise SettingsTransferError(
            f"Unsupported --format value {explicit_format!r}. Choose 'yaml' or 'json'."
        )
    if output is not None and output.suffix.lower() == ".json":
        return "json"
    return "yaml"


@settings_app.command("export")
def export_settings_cmd(
    output: Optional[Path] = typer.Option(
        None,
        "--output",
        "-o",
        help = "Write exported settings to this file (omit or use '-' for stdout).",
    ),
    fmt: Optional[str] = typer.Option(
        None,
        "--format",
        help = "Output format: 'yaml' or 'json' (defaults to yaml, or json for .json output files).",
    ),
    portable_only: bool = typer.Option(
        False,
        "--portable-only",
        help = "Export only portable settings and omit machine-specific values.",
    ),
    studio_home: Optional[Path] = typer.Option(
        None,
        "--studio-home",
        help = "Override the Studio home directory containing studio.db.",
    ),
) -> None:
    """Export current Unsloth Studio settings without secrets or credentials."""
    try:
        resolved_home = resolve_studio_home(studio_home)
        output_to_stdout = output is None or str(output) == "-"
        chosen_fmt = _infer_export_format(None if output_to_stdout else output, fmt)
        raw_settings, read_warnings, _db_exists = read_studio_settings(resolved_home)
        result = build_export_result(
            raw_settings,
            portable_only = portable_only,
            read_warnings = read_warnings,
        )
        serialized = serialize_settings_document(result.document, fmt = chosen_fmt)
    except (SettingsTransferError, OSError, sqlite3.Error) as exc:
        typer.echo(f"Error: {exc}", err = True)
        raise typer.Exit(code = 1) from exc

    for warning in result.warnings:
        typer.echo(f"Warning: {warning}", err = True)

    if output_to_stdout:
        typer.echo(serialized, nl = False)
        return

    assert output is not None
    try:
        _atomic_write_text(output, serialized)
    except OSError as exc:
        typer.echo(f"Error writing '{output}': {exc}", err = True)
        raise typer.Exit(code = 1) from exc

    summary = (
        f"Exported {result.portable_count} portable"
        + ("" if portable_only else f" and {result.machine_count} machine-specific")
        + f" setting(s) to {output}"
    )
    if result.excluded_keys:
        summary += f" (excluded {len(result.excluded_keys)} secret/ephemeral key(s))"
    typer.echo(summary)


@settings_app.command("import")
def import_settings_cmd(
    file: Path = typer.Argument(
        ...,
        help = "Path to a YAML or JSON settings file exported by `unsloth settings export` (or '-' for stdin).",
    ),
    include_machine: bool = typer.Option(
        False,
        "--include-machine",
        help = "Also apply machine-specific settings (paths, device choices, VRAM limits, LAN bindings).",
    ),
    replace: bool = typer.Option(
        False,
        "--replace",
        help = "Remove existing settings in the imported scope that are absent from the file (never removes secrets or auth state).",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help = "Show the diff preview without modifying studio.db.",
    ),
    yes: bool = typer.Option(
        False,
        "--yes",
        "-y",
        help = "Apply changes without prompting for confirmation.",
    ),
    studio_home: Optional[Path] = typer.Option(
        None,
        "--studio-home",
        help = "Override the Studio home directory containing studio.db.",
    ),
) -> None:
    """Preview and apply exported Unsloth Studio settings to a fresh or existing installation."""
    try:
        if str(file) == "-":
            raw_text = sys.stdin.read()
            source_name = "<stdin>"
        else:
            if not file.is_file():
                raise SettingsTransferError(f"Settings file not found: {file}")
            raw_text = file.read_text(encoding = "utf-8")
            source_name = str(file)

        document = parse_settings_document(raw_text, source_name = source_name)
        resolved_home = resolve_studio_home(studio_home)
        current_settings, read_warnings, db_exists = read_studio_settings(resolved_home)
        plan = plan_settings_import(
            document,
            current_settings,
            studio_home = resolved_home,
            db_exists = db_exists,
            include_machine = include_machine,
            replace = replace,
        )
    except (SettingsTransferError, OSError, sqlite3.Error) as exc:
        typer.echo(f"Error: {exc}", err = True)
        raise typer.Exit(code = 1) from exc

    for warning in read_warnings:
        typer.echo(f"Warning: {warning}", err = True)

    typer.echo(format_import_diff(plan))

    if not plan.has_changes:
        return

    if dry_run:
        typer.echo("Dry run: no changes applied.")
        return

    if not yes:
        if not _stdin_is_interactive():
            typer.echo(
                "Error: Refusing to apply settings without confirmation in non-interactive mode. "
                "Re-run with --yes to apply or --dry-run to preview.",
                err = True,
            )
            raise typer.Exit(code = 1)
        if not typer.confirm("Apply these settings changes?", default = False):
            typer.echo("Aborted; no changes applied.")
            return

    try:
        counts = apply_settings_import(resolved_home, plan)
    except (OSError, sqlite3.Error) as exc:
        typer.echo(f"Error applying settings: {exc}", err = True)
        raise typer.Exit(code = 1) from exc

    typer.echo(
        f"Applied {counts['added']} added, {counts['changed']} changed, "
        f"{counts['removed']} removed setting(s)."
    )
