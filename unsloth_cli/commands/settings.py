# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Export and import Unsloth Studio settings across installations."""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone
import ipaddress
import json
import math
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import platform
import re
import sqlite3
import stat
import sys
import tempfile
from typing import Any, Callable, Mapping, Optional
from urllib.parse import parse_qsl, unquote, urlsplit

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

# Settings whose changes affect process-level environment/clients/listeners or resident runtimes
# and require restarting a running Unsloth Studio server to take effect (since `unsloth settings
# import` writes SQLite out-of-process rather than invoking live server reload/unload hooks).
RESTART_REQUIRED_SETTING_KEYS: frozenset[str] = frozenset(
    {
        # Hub environment & client refresh
        "hub_hf_endpoint",
        "hub_datasets_server_follows_endpoint",
        "hub_source",
        # Resident SystemOne runtime
        "systemone_enabled",
        "systemone_model",
        "systemone_backend",
        "systemone_native_ctx",
        "systemone_device",
        "systemone_connection_modalities",
        # Resident RAG embedding runtime
        "rag_embedding_model",
        "rag_embedding_gguf_repo",
        "rag_embedding_backend",
        "rag_embedding_resolution",
        "rag_embedding_device",
        # STT, video, and model memory / residency runtimes
        "stt_device",
        "developer_mode_video_cpu",
        "vram_budget_fraction",
        "model_memory_keep_resident",
        "model_memory_no_ram_reserve",
        "keep_multiple_models_loaded",
        "multi_model_mode",
        # Paths, binaries, and server listeners / startup hooks
        "hugging_face_cache_home",
        "projects_home",
        "custom_llama_cpp_path",
        "trusted_tool_folders",
        "lan_access_auto_start",
        "lan_access_port",
        "lan_access_addresses",
        "remote_access_auto_start",
        "helper_model_preload_on_startup",
        "ml_library_warmup_features",
        "studio_mcp_enabled",
        "studio_mcp_disabled_tools",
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
    # Mirrors `studio/backend/utils/log_redaction.py` token patterns plus PEM private keys.
    re.compile(r"hf_(?:oauth_[A-Za-z0-9._~+/=-]{20,}|[A-Za-z0-9]{16,})"),
    re.compile(
        r"(?<![A-Za-z0-9-])sk-(?:proj-|ant-(?:api\d{2}-)?|or-v1-|live-|test-)?[A-Za-z0-9_\-]{16,}"
        r"|(?<![A-Za-z0-9])sk-unsloth-\w+"
    ),
    re.compile(r"\b(?:gsk_|xai-|glpat-|xox[abpsr]-|ya29\.)[A-Za-z0-9_.\-]{16,}"),
    re.compile(r"\b(?:ghp_|gho_|ghu_|ghs_|ghr_|github_pat_)[A-Za-z0-9_.\-]+"),
    re.compile(r"\bAIza[0-9A-Za-z_\-]{25,}"),
    re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    re.compile(r"\beyJ[A-Za-z0-9_\-]{6,}\.[A-Za-z0-9_\-]{6,}\.[A-Za-z0-9_\-]{5,}"),
    re.compile(r"(?i)\b(?:Bearer|Basic)\s+[A-Za-z0-9_\-\.=+/]{16,}\b"),
    re.compile(
        r"(?i)(?:proxy-)?authorization[\"']?\s*[:=]\s*[\"']?"
        r"(?:bearer|basic|digest|token|apikey)\s+[^\s\"',}\]]+"
    ),
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"),
)

_URL_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9+.\-]*://[^\s\"'<>]+")
_URL_SECRET_QUERY_PARAMS = frozenset(
    {
        "sig",
        "signature",
        "x_amz_signature",
        "x_amz_security_token",
        "x_amz_credential",
        "x_goog_signature",
        "x_goog_credential",
        "jwt",
        "auth",
        "key",
        "apikey",
        "api_key",
        "access_token",
        "refresh_token",
        "id_token",
        "client_secret",
    }
)
_HUB_ENDPOINT_FORBIDDEN_CHARS = frozenset(" \t\r\n\f\v;,'\"\\")
_MODEL_ALIAS_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_MODEL_ALIAS_LOAD_SETTING_KEYS = frozenset({"max_seq_length", "kv_cache_dtype", "speculative_type"})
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

_OVERRIDE_SPECULATIVE_TYPES = _MODEL_ALIAS_SPECULATIVE_TYPES | {"eagle3"}
_OVERRIDE_LOAD_MODES = frozenset({"none", "mmap", "mlock", "mmap+mlock", "dio"})
_OVERRIDE_MLX_KV_QUANT = frozenset({"8", "6", "5", "4", "3", "2", "tq-4", "tq-3.5", "tq-3", "tq-2"})
_OVERRIDE_MLX_KV_BITS = frozenset({2, 3, 4, 5, 6, 8})
_OVERRIDE_NPU_POWER_MODES = frozenset({"powersaver", "balanced", "performance", "turbo"})
_OVERRIDE_GPU_MEMORY_MODES = frozenset({"auto", "manual"})
_OVERRIDE_GPU_INDEX_KINDS = frozenset({"physical", "vulkan", "cuda_device"})
_OVERRIDE_ENGRAM_PRECISION_RE = re.compile(r"^[A-Za-z0-9_]{1,32}$")
_OVERRIDE_MAX_CHAT_TEMPLATE_BYTES = 512 * 1024
_OVERRIDE_ALLOWED_KEYS = frozenset(
    {
        "engine",
        "engine_parallelism",
        "engine_precision",
        "engine_kv_cache_dtype",
        "engine_seed",
        "engine_gpu_memory_utilization",
        "llama_extra_args",
        "max_seq_length",
        "custom_context_length",
        "kv_cache_dtype",
        "mlx_kv_quant",
        "mlx_kv_bits",
        "speculative_type",
        "spec_draft_n_max",
        "spec_draft_model",
        "spec_draft_cache_type",
        "n_parallel",
        "reasoning_budget",
        "reasoning_budget_message",
        "n_batch",
        "n_ubatch",
        "load_mode",
        "engram_precision",
        "ctx_checkpoints",
        "cache_ram",
        "tensor_parallel",
        "mlx_int8_prefill",
        "mlx_ane_prefill",
        "mlx_fast_verify",
        "mlx_preserve_dtype",
        "npu_power_mode",
        "npu_prefill_chunk_len",
        "npu_img_pre_resize",
        "mlx_ple_offload",
        "mlx_expert_offload",
        "load_in_4bit",
        "disable_vision",
        "chat_template_override",
        "gpu_memory_mode",
        "gpu_layers",
        "n_cpu_moe",
        "gpu_ids",
        "gpu_index_kind",
        "tensor_split",
    }
)
_OVERRIDE_HOST_LOCAL_GPU_KEYS = frozenset({"gpu_ids", "gpu_index_kind", "tensor_split"})
_LLAMA_HOST_LOCAL_DEVICE_FLAGS = frozenset(
    {"--device", "-dev", "--main-gpu", "-mg", "--tensor-split", "-ts"}
)
_LLAMA_EXTRA_ARGS_DENYLIST = frozenset(
    {
        "-np",
        "--parallel",
        "--n-parallel",
        "-m",
        "--model",
        "-a",
        "--alias",
        "-mu",
        "--model-url",
        "-dr",
        "--docker-repo",
        "-hf",
        "-hfr",
        "--hf-repo",
        "-hff",
        "--hf-file",
        "-hfv",
        "-hfrv",
        "--hf-repo-v",
        "-hffv",
        "--hf-file-v",
        "-hft",
        "--hf-token",
        "-mmu",
        "--mmproj-url",
        "--host",
        "--port",
        "--path",
        "--api-prefix",
        "--reuse-port",
        "--api-key",
        "--api-key-file",
        "--ssl-key-file",
        "--ssl-cert-file",
        "--webui",
        "--no-webui",
        "--ui",
        "--no-ui",
        "--ui-config",
        "--webui-config",
        "--ui-config-file",
        "--webui-config-file",
        "--ui-mcp-proxy",
        "--webui-mcp-proxy",
        "--no-ui-mcp-proxy",
        "--no-webui-mcp-proxy",
        "--models-dir",
        "--models-preset",
        "--models-max",
        "--models-autoload",
        "--no-models-autoload",
        "--embedding",
        "--embeddings",
        "--rerank",
        "--reranking",
        "--pooling",
        "--tools",
        "-ag",
        "--agent",
        "-no-ag",
        "--no-agent",
        "--tools-runtime",
        "--mcp-servers-config",
        "--mcp-servers-json",
        "--cors-origins",
        "--cors-headers",
        "--cors-methods",
        "--cors-credentials",
        "--no-cors-credentials",
        "--media-path",
        "--log-file",
        "--log-disable",
        "--slot-save-path",
        "-h",
        "--help",
        "--usage",
        "--version",
        "--list-devices",
        "-cl",
        "--cache-list",
        "--completion-bash",
    }
)
_LLAMA_EXTRA_ARGS_MAX_TOKENS = 256
_LLAMA_EXTRA_ARGS_MAX_BYTES_POSIX = 32 * 1024
_LLAMA_EXTRA_ARGS_MAX_BYTES_WINDOWS = 24 * 1024
_WINDOWS_COMMAND_LIMIT = 32767
_WINDOWS_COMMAND_RESERVE = 8192


def _max_llama_extra_args_bytes() -> int:
    return (
        _LLAMA_EXTRA_ARGS_MAX_BYTES_WINDOWS
        if sys.platform == "win32"
        else _LLAMA_EXTRA_ARGS_MAX_BYTES_POSIX
    )


_LLAMA_TWO_VALUE_FLAGS = frozenset({"--control-vector-layer-range"})
_LLAMA_OPTIONAL_TWO_VALUE_FLAGS = frozenset({"--lora-scaled", "--control-vector-scaled"})
_LLAMA_CONTEXT_FLAGS = frozenset({"-c", "--ctx-size"})
_LLAMA_CACHE_FLAGS = frozenset({"-ctk", "--cache-type-k", "-ctv", "--cache-type-v"})
_LLAMA_SPLIT_MODE_FLAGS = frozenset({"-sm", "--split-mode"})
_LLAMA_SPLIT_MODE_VALUES = frozenset({"none", "layer", "row", "tensor"})
_LLAMA_GPU_LAYER_FLAGS = frozenset({"-ngl", "--gpu-layers", "--n-gpu-layers"})
_LLAMA_TENSOR_SPLIT_FLAGS = frozenset({"-ts", "--tensor-split"})
_LLAMA_REASONING_BUDGET_FLAGS = frozenset({"--reasoning-budget"})
_LLAMA_REASONING_BUDGET_MESSAGE_FLAGS = frozenset({"--reasoning-budget-message"})
_LLAMA_BATCH_FLAGS = frozenset({"-b", "--batch-size"})
_LLAMA_VALUE_VALIDATED_FLAGS = (
    _LLAMA_CONTEXT_FLAGS
    | _LLAMA_CACHE_FLAGS
    | _LLAMA_SPLIT_MODE_FLAGS
    | _LLAMA_GPU_LAYER_FLAGS
    | _LLAMA_TENSOR_SPLIT_FLAGS
    | _LLAMA_REASONING_BUDGET_FLAGS
    | _LLAMA_REASONING_BUDGET_MESSAGE_FLAGS
    | _LLAMA_BATCH_FLAGS
)
# Flags whose value is free text, inline grammar/JSON/template, regex, or validated non-path data
# (never a filesystem path, so slashes/URLs/backslashes inside their value must not trigger path filtering).
_LLAMA_NON_PATH_VALUE_FLAGS = _LLAMA_VALUE_VALIDATED_FLAGS | frozenset(
    {
        "--grammar",
        "-j",
        "--json-schema",
        "--chat-template",
        "--chat-template-kwargs",
        "-ot",
        "--override-tensor",
    }
)
_HF_REPO_SEGMENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
# Flags in `llama_server_args.OWNER_ONLY_PATH_FLAGS` that always take local filesystem paths.
_LLAMA_LOCAL_PATH_FLAGS = frozenset(
    {
        "-mm",
        "--mmproj",
        "--spec-draft-model",
        "-md",
        "--model-draft",
        "-mv",
        "--model-vocoder",
        "--shard",
        "--ple",
        "--lora",
        "--lora-scaled",
        "--control-vector",
        "--control-vector-scaled",
        "--chat-template-file",
        "--grammar-file",
        "-jf",
        "--json-schema-file",
        "-lcs",
        "--lookup-cache-static",
        "-lcd",
        "--lookup-cache-dynamic",
        "--log-prompts-dir",
        "--video-ffmpeg-dir",
        # Host-local RPC tensor dispatch (also in llama_server_args.OWNER_ONLY_PATH_FLAGS).
        "--rpc",
    }
)
_LOCAL_FILE_EXTENSIONS = (
    ".gguf",
    ".bin",
    ".safetensors",
    ".pt",
    ".pth",
    ".onnx",
    ".mlx",
    ".jinja",
    ".jinja2",
    ".gbnf",
    ".json",
    ".txt",
    ".yaml",
    ".yml",
    ".ckpt",
    ".pkl",
    ".tar",
    ".zip",
    ".gz",
)

_CLIENT_GLASS_MATERIALS = frozenset(
    {"transparent", "frosted", "blurred", "liquid", "liquid-3d", "macos"}
)
_CLIENT_DISPLAY_VISIBILITIES = frozenset({"collapsed", "auto", "expanded"})
_CLIENT_PASTED_TEXT_MIN_CHARS = frozenset({0, 2000, 4000, 8000, 16000})

_PERSONALIZATION_HEX_COLOR_RE = re.compile(r"^#[0-9a-fA-F]{6}$")
_PERSONALIZATION_FONT_FORBIDDEN = frozenset(";{}()<>\"'\\/,`")
_PERSONALIZATION_FONT_DATA_URL_RE = re.compile(
    r"^data:(?:font/(?:woff2?|ttf|otf|sfnt)"
    r"|application/(?:octet-stream|x-font-\w+|font-\w+));base64,[A-Za-z0-9+/=]+$"
)
_PERSONALIZATION_GREETING_DATA_URL_RE = re.compile(
    r"^data:image/(?:png|jpeg|webp|gif);base64,[A-Za-z0-9+/=]+$"
)
_PERSONALIZATION_SIDEBAR_MENU_IDS = frozenset(
    {"api", "darkMode", "guidedTour", "profile", "appearance", "resources", "chat", "connections"}
)
_PERSONALIZATION_SIDEBAR_NAV_IDS = frozenset(
    {
        "hub",
        "projects",
        "library",
        "images",
        "video",
        "audio",
        "train",
        "recipes",
        "export",
        "api",
        "tasks",
        "translate",
    }
)
_PERSONALIZATION_MAX_AVATAR_BYTES = 512 * 1024
_PERSONALIZATION_MAX_GREETING_ICON_BYTES = 96 * 1024
_PERSONALIZATION_MAX_FONT_DATA_URL_LEN = 2_200_000
_PERSONALIZATION_MAX_TOTAL_FONT_DATA_URL_LEN = 4_400_000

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
    expected_managed_snapshot: dict[str, Any] = field(default_factory = dict)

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

    @property
    def restart_required_keys(self) -> list[str]:
        return sorted(
            {change.key for change in self.changes if change.key in RESTART_REQUIRED_SETTING_KEYS}
        )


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


def _query_or_fragment_has_secret(raw_params: str) -> bool:
    if not raw_params:
        return False
    for param_name, _param_value in parse_qsl(raw_params, keep_blank_values = True):
        normalized = _CAMEL_BOUNDARY.sub(r"\1_\2", param_name).replace("-", "_").lower()
        if normalized in _URL_SECRET_QUERY_PARAMS or _looks_like_secret_key(param_name):
            return True
    return False


def _url_has_credentials(candidate: str) -> bool:
    """Return True if a URL (or embedded URL) carries userinfo or secret query/fragment params."""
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
        if _query_or_fragment_has_secret(parts.query) or _query_or_fragment_has_secret(
            parts.fragment
        ):
            return True
    return False


def _looks_like_secret_value(value: str) -> bool:
    if _url_has_credentials(value):
        return True
    return any(pattern.search(value) for pattern in _SECRET_VALUE_PATTERNS)


def _is_loopback_host(hostname: Optional[str]) -> bool:
    if not hostname:
        return False
    host = hostname.strip("[]").lower().rstrip(".")
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        addr: ipaddress.IPv4Address | ipaddress.IPv6Address | None = ipaddress.ip_address(host)
    except ValueError:
        addr = None
    if addr is None:
        # Normalize POSIX inet_aton shorthand/octal/hex/integer IPv4 forms (e.g. 127.1,
        # 0177.0.0.1, 0x7f000001, 2130706433, 0) without performing DNS lookups.
        import socket
        try:
            packed = socket.inet_aton(host)
        except OSError:
            return False
        addr = ipaddress.IPv4Address(packed)
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    return addr.is_loopback or addr.is_unspecified


def _validate_hub_endpoint(
    raw: Any,
    *,
    key: str = "hub_hf_endpoint",
    allow_loopback: bool = False,
) -> str:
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
        raise SettingsTransferError(f"Setting '{key}' must not include a query string or fragment.")
    try:
        _ = parts.port
    except ValueError as exc:
        raise SettingsTransferError(f"Setting '{key}' has an invalid port.") from exc
    if parts.netloc.endswith(":"):
        raise SettingsTransferError(f"Setting '{key}' has an empty port.")
    if "*" in parts.netloc:
        raise SettingsTransferError(f"Setting '{key}' must not contain a wildcard host.")
    if _is_loopback_host(parts.hostname):
        if not allow_loopback:
            raise SettingsTransferError(
                f"Setting '{key}' points to a loopback host, which is host-local and not portable."
            )
    elif parts.scheme == "http":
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


def _v_enum(
    choices: tuple[str, ...],
    *,
    allow_none: bool = False,
    allow_empty: bool = False,
) -> Callable[[str, Any], None]:
    allowed = frozenset(choices)

    def _check(key: str, value: Any) -> None:
        if value is None and allow_none:
            return
        if value == "" and allow_empty:
            return
        if not isinstance(value, str) or value not in allowed:
            raise SettingsTransferError(f"Setting '{key}' must be one of: {', '.join(choices)}.")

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


def _to_finite_float(path: str, value: Any) -> float:
    try:
        numeric = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise SettingsTransferError(f"Setting '{path}' has an out-of-range numeric value.") from exc
    if not math.isfinite(numeric):
        raise SettingsTransferError(f"Setting '{path}' contains a non-finite number.")
    return numeric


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
        numeric = _to_finite_float(key, value)
        if min_value is not None and numeric < min_value:
            raise SettingsTransferError(f"Setting '{key}' must be >= {min_value}.")
        if max_value is not None and numeric > max_value:
            raise SettingsTransferError(f"Setting '{key}' must be <= {max_value}.")

    return _check


_MACHINE_PATH_SCALAR_KEYS: frozenset[str] = frozenset(
    {
        "hugging_face_cache_home",
        "projects_home",
        "custom_llama_cpp_path",
    }
)
_MACHINE_PATH_LIST_KEYS: frozenset[str] = frozenset(
    {
        "hugging_face_cache_history",
        "hugging_face_download_homes",
        "projects_home_history",
        "trusted_tool_folders",
    }
)


def _looks_like_local_path(value: str) -> bool:
    """Return True if a model/repo reference looks like a local filesystem path rather than a Hub ID."""
    s = value.strip()
    if not s:
        return False
    if s.startswith(("/", "\\", "~", "./", "../", ".\\", "..\\")):
        return True
    if PurePosixPath(s).is_absolute() or PureWindowsPath(s).is_absolute():
        return True
    if len(s) >= 2 and s[0].isalpha() and s[1] == ":" and ("\\" in s or "/" in s or len(s) == 2):
        return True
    if "\\" in s:
        return True
    # Bare relative paths: traversal segments, deeper than `org/repo`, or local file extensions.
    parts = s.split("/")
    if ".." in parts or "." in parts or len(parts) > 2:
        return True
    lower = s.lower()
    if any(lower.endswith(ext) for ext in _LOCAL_FILE_EXTENSIONS):
        return True
    return False


_VALIDATION_STUDIO_HOME: ContextVar[Optional[Path]] = ContextVar(
    "_VALIDATION_STUDIO_HOME", default = None
)


def _is_local_path_reference(value: str, *, studio_home: Optional[Path] = None) -> bool:
    """Return True if a portable model reference is a local path syntactically or exists on disk."""
    if _looks_like_local_path(value):
        return True
    s = value.strip()
    if not s:
        return False
    effective_home = studio_home if studio_home is not None else _VALIDATION_STUDIO_HOME.get()
    try:
        expanded = Path(os.path.expanduser(s))
        if expanded.exists():
            return True
        if (
            effective_home is not None
            and not expanded.is_absolute()
            and (effective_home / s).exists()
        ):
            return True
    except OSError:
        return False
    return False


def _is_valid_hub_repo_id(value: str) -> bool:
    """Return True if `value` has strict `owner/repo` Hub ID syntax (optional `:quant` tag)."""
    s = value.strip()
    base = s.split(":", 1)[0]
    parts = base.split("/")
    if len(parts) != 2:
        return False
    return all(bool(_HF_REPO_SEGMENT_RE.fullmatch(part)) for part in parts)


def _v_portable_model_ref(
    *,
    allow_none: bool = False,
    non_empty: bool = False,
    max_length: Optional[int] = None,
    allow_connection: bool = False,
) -> Callable[[str, Any], None]:
    base_check = _v_str(allow_none = allow_none, non_empty = non_empty, max_length = max_length)

    def _check(key: str, value: Any) -> None:
        base_check(key, value)
        if isinstance(value, str) and _is_local_path_reference(value):
            raise SettingsTransferError(
                f"Setting '{key}' cannot reference a local filesystem path ({value!r}) in portable settings."
            )
        if _is_external_connection_model_ref(value):
            raise SettingsTransferError(
                f"Setting '{key}' cannot use an 'external::' connection ID ({value!r})."
            )
        if not allow_connection and _is_connection_model_ref(value):
            raise SettingsTransferError(
                f"Setting '{key}' cannot use a 'connection:' model ID ({value!r})."
            )

    return _check


def _v_portable_pin_list(*, max_items: int) -> Callable[[str, Any], None]:
    base_check = _v_str_list(allow_none = True, max_items = max_items, non_empty_items = True)

    def _check(key: str, value: Any) -> None:
        base_check(key, value)
        if isinstance(value, list):
            for idx, item in enumerate(value):
                if _is_local_path_reference(item):
                    raise SettingsTransferError(
                        f"Setting '{key}[{idx}]' cannot reference a local filesystem path ({item!r}) in portable settings."
                    )

    return _check


def _is_syntactically_absolute_path(value: str) -> bool:
    if not value or not value.strip() or "\x00" in value:
        return False
    # Reject bare leading/trailing whitespace around paths.
    if value != value.strip():
        return False
    return PurePosixPath(value).is_absolute() or PureWindowsPath(value).is_absolute()


def _v_abs_path(
    *, allow_none: bool = False, max_length: Optional[int] = None
) -> Callable[[str, Any], None]:
    def _check(key: str, value: Any) -> None:
        if value is None and allow_none:
            return
        if not isinstance(value, str):
            expected = (
                "an absolute path string or null" if allow_none else "an absolute path string"
            )
            raise SettingsTransferError(f"Setting '{key}' must be {expected}.")
        if max_length is not None and len(value) > max_length:
            raise SettingsTransferError(
                f"Setting '{key}' exceeds maximum length of {max_length} characters."
            )
        if not _is_syntactically_absolute_path(value):
            raise SettingsTransferError(
                f"Setting '{key}' must be a non-empty absolute path (got {value!r})."
            )

    return _check


def _v_abs_path_list(*, max_items: Optional[int] = None) -> Callable[[str, Any], None]:
    def _check(key: str, value: Any) -> None:
        if not isinstance(value, list):
            raise SettingsTransferError(f"Setting '{key}' must be a list of absolute path strings.")
        if max_items is not None and len(value) > max_items:
            raise SettingsTransferError(f"Setting '{key}' has too many entries (max {max_items}).")
        for idx, item in enumerate(value):
            if not isinstance(item, str) or not _is_syntactically_absolute_path(item):
                raise SettingsTransferError(
                    f"Setting '{key}[{idx}]' must be a non-empty absolute path (got {item!r})."
                )

    return _check


_SENSITIVE_PATH_COMPONENTS: frozenset[str] = frozenset(
    {
        ".aws",
        ".azure",
        ".config",
        ".docker",
        ".gcloud",
        ".gnupg",
        ".huggingface",
        ".kaggle",
        ".kube",
        ".modelscope",
        ".ngc",
        ".local",
        ".mozilla",
        ".pki",
        ".thunderbird",
        ".ssh",
        ".1password",
        ".bitwarden",
        ".password-store",
        "1password",
        "bitwarden",
        "keychains",
        "keyrings",
        "mozilla",
        "thunderbird",
    }
)

_SENSITIVE_PATH_CHECKED_KEYS: frozenset[str] = frozenset(
    {
        "hugging_face_cache_home",
        "hugging_face_cache_history",
        "hugging_face_download_homes",
        "projects_home",
        "projects_home_history",
        "trusted_tool_folders",
    }
)


def _denied_system_path_prefixes() -> list[str]:
    system = platform.system()
    if system == "Linux":
        return ["/proc", "/sys", "/dev", "/etc", "/boot", "/run"]
    if system == "Darwin":
        return [
            "/System",
            "/Library",
            "/dev",
            "/etc",
            "/private/etc",
            "/tmp",
            "/private/tmp",
            "/var",
            "/private/var",
        ]
    if system == "Windows":
        win = os.environ.get("SystemRoot", r"C:\Windows")
        pf = os.environ.get("ProgramFiles", r"C:\Program Files")
        pf86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
        return [os.path.normcase(p) for p in (win, pf, pf86)]
    return []


def _is_linux_run_media_path(resolved_path: str) -> bool:
    """True for Linux removable-media paths under `/run/media/<user>/<volume>`."""
    if platform.system() != "Linux":
        return False
    normalized = os.path.normpath(resolved_path)
    root = os.path.normpath(os.path.realpath("/run/media"))
    try:
        rel = os.path.relpath(normalized, root)
    except ValueError:
        return False
    if rel in (".", "..") or rel.startswith(f"..{os.sep}"):
        return False
    parts = [part for part in rel.split(os.sep) if part]
    return len(parts) >= 2 and all(part not in (".", "..") for part in parts[:2])


def _is_denied_system_path(resolved_path: str) -> bool:
    system = platform.system()
    if system == "Windows":
        check = os.path.normcase(resolved_path)
        for extended, plain in (("\\\\?\\unc\\", "\\\\"), ("\\\\?\\", "")):
            if check.startswith(extended):
                check = plain + check[len(extended) :]
                break
        sep = "\\"
    elif system == "Darwin":
        check = resolved_path.casefold()
        sep = "/"
    else:
        check = resolved_path
        sep = "/"

    for prefix in _denied_system_path_prefixes():
        cmp_prefix = prefix.casefold() if system == "Darwin" else prefix
        if check == cmp_prefix or check.startswith(cmp_prefix + sep):
            if prefix == "/run" and _is_linux_run_media_path(check):
                continue
            return True
    return False


def _contains_sensitive_path_component(resolved_path: str) -> bool:
    parts = os.path.normpath(resolved_path).split(os.sep)
    return any(part.lower() in _SENSITIVE_PATH_COMPONENTS for part in parts)


def _validate_single_host_path(key: str, raw_value: str, *, check_sensitive: bool) -> None:
    candidate = Path(raw_value)
    if not candidate.is_absolute():
        raise SettingsTransferError(
            f"Setting '{key}' ({raw_value!r}) is not a valid absolute path for this OS."
        )
    try:
        resolved = candidate.resolve(strict = False)
    except (OSError, RuntimeError, ValueError) as exc:
        raise SettingsTransferError(
            f"Setting '{key}' ({raw_value!r}) cannot be resolved on this host."
        ) from exc
    if resolved.parent == resolved:
        raise SettingsTransferError(
            f"Setting '{key}' ({raw_value!r}) cannot point to the filesystem or drive root."
        )
    resolved_str = str(resolved)
    if _is_denied_system_path(resolved_str):
        raise SettingsTransferError(
            f"Setting '{key}' ({raw_value!r}) points into a denied system folder."
        )
    if check_sensitive and _contains_sensitive_path_component(resolved_str):
        raise SettingsTransferError(
            f"Setting '{key}' ({raw_value!r}) points into a credential or sensitive config folder."
        )


def _validate_host_machine_paths(machine_specific: Mapping[str, Any]) -> None:
    """When `--include-machine` is active, enforce host-OS path validity and Studio's path policy."""
    for key in _MACHINE_PATH_SCALAR_KEYS:
        if key not in machine_specific:
            continue
        value = machine_specific[key]
        if value is None:
            continue
        if not isinstance(value, str):
            raise SettingsTransferError(
                f"Setting '{key}' ({value!r}) is not a valid absolute path for this OS."
            )
        _validate_single_host_path(
            key,
            value,
            check_sensitive = key in _SENSITIVE_PATH_CHECKED_KEYS,
        )
    for key in _MACHINE_PATH_LIST_KEYS:
        if key not in machine_specific:
            continue
        values = machine_specific[key]
        if not isinstance(values, list):
            continue
        check_sensitive = key in _SENSITIVE_PATH_CHECKED_KEYS
        for idx, item in enumerate(values):
            if not isinstance(item, str):
                raise SettingsTransferError(
                    f"Setting '{key}[{idx}]' ({item!r}) is not a valid absolute path for this OS."
                )
            _validate_single_host_path(
                f"{key}[{idx}]",
                item,
                check_sensitive = check_sensitive,
            )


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
            raise SettingsTransferError(f"Setting '{key}' has too many entries (max {max_items}).")
        for idx, item in enumerate(value):
            if not isinstance(item, str):
                raise SettingsTransferError(f"Setting '{key}[{idx}]' must be a string.")
            if non_empty_items and not item.strip():
                raise SettingsTransferError(f"Setting '{key}[{idx}]' must be a non-empty string.")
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


def _v_dict(
    *, allow_none: bool = False, values_must_be_dicts: bool = False
) -> Callable[[str, Any], None]:
    def _check(key: str, value: Any) -> None:
        if value is None and allow_none:
            return
        if not isinstance(value, dict):
            expected = "a mapping or null" if allow_none else "a mapping"
            raise SettingsTransferError(f"Setting '{key}' must be {expected}.")
        if values_must_be_dicts:
            for sub_key, sub_val in value.items():
                if not isinstance(sub_val, dict):
                    raise SettingsTransferError(f"Setting '{key}.{sub_key}' must be a mapping.")

    return _check


def _escape_terminal_text(text: str) -> str:
    """Escape ASCII/C1 control characters (including ANSI CSI/OSC and newlines) for safe terminal output."""
    out: list[str] = []
    for ch in text:
        code = ord(ch)
        if code < 0x20 or code == 0x7F or 0x80 <= code <= 0x9F:
            out.append(ch.encode("unicode_escape").decode("ascii"))
        else:
            out.append(ch)
    return "".join(out)


def _scan_local_model_ids_in_dir(
    root: Path,
    *,
    recursive: bool = False,
    max_depth: int = 4,
    max_entries: int = 2000,
) -> set[str]:
    found: set[str] = set()
    if not root.is_dir():
        return found
    stack: list[tuple[Path, int]] = [(root, 0)]
    visited_dirs: set[str] = set()
    scanned = 0
    while stack and scanned < max_entries:
        current, depth = stack.pop()
        try:
            real = str(current.resolve())
        except OSError:
            continue
        if real in visited_dirs:
            continue
        visited_dirs.add(real)
        try:
            with os.scandir(current) as it:
                for entry in it:
                    scanned += 1
                    if scanned > max_entries:
                        break
                    name = entry.name
                    if not name or name.startswith("."):
                        continue
                    try:
                        is_dir = entry.is_dir(follow_symlinks = False)
                        is_file = entry.is_file(follow_symlinks = False)
                    except OSError:
                        continue
                    if is_dir:
                        found.add(name.lower())
                        if recursive and depth < max_depth:
                            stack.append((Path(entry.path), depth + 1))
                    elif is_file and name.lower().endswith(".gguf"):
                        found.add(name[:-5].lower())
        except OSError:
            continue
    return found


_SYSTEMONE_RESERVED_ALIASES = frozenset(
    {"default", "laya", "jev-latest", "jev-preview", "openjev-latest", "laya-local"}
)


def _destination_reserved_alias_names(studio_home: Optional[Path]) -> set[str]:
    """Collect model IDs on the destination installation that an alias must not shadow."""
    taken: set[str] = {m.lower() for m in _SYSTEMONE_CATALOG_MODELS}
    taken.update(_SYSTEMONE_RESERVED_ALIASES)
    if studio_home is None:
        return taken

    for subdir in ("outputs", "models"):
        taken.update(_scan_local_model_ids_in_dir(studio_home / subdir, recursive = False))

    db_path = studio_settings_db_path(studio_home)
    try:
        st = os.stat(db_path)
    except OSError:
        return taken
    if not stat.S_ISREG(st.st_mode):
        return taken

    conn = sqlite3.connect(str(db_path), timeout = 5.0)
    try:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
        if "scan_folders" in tables:
            cols = {row[1] for row in conn.execute("PRAGMA table_info(scan_folders)").fetchall()}
            if "path" in cols:
                rec_expr = "recursive" if "recursive" in cols else "0"
                for folder_path, rec in conn.execute(
                    f"SELECT path, {rec_expr} FROM scan_folders"
                ).fetchall():
                    if isinstance(folder_path, str) and folder_path.strip():
                        taken.update(
                            _scan_local_model_ids_in_dir(
                                Path(folder_path).expanduser(), recursive = bool(rec)
                            )
                        )
        if "training_runs" in tables:
            cols = {row[1] for row in conn.execute("PRAGMA table_info(training_runs)").fetchall()}
            if "output_dir" in cols:
                for (output_dir,) in conn.execute(
                    "SELECT output_dir FROM training_runs WHERE output_dir IS NOT NULL"
                ).fetchall():
                    if isinstance(output_dir, str) and output_dir.strip():
                        base = os.path.basename(output_dir.replace("\\", "/").rstrip("/"))
                        if base:
                            taken.add(base.lower())
    except sqlite3.Error:
        pass
    finally:
        conn.close()

    for provider in _read_enabled_studio_providers(studio_home):
        for model_id in provider.get("models", ()):
            if isinstance(model_id, str) and model_id.strip():
                taken.add(model_id.strip().lower())

    return taken


def _v_model_aliases(key: str, value: Any) -> None:
    if value is None:
        return
    if not isinstance(value, list):
        raise SettingsTransferError(f"Setting '{key}' must be a list of alias mappings.")
    if len(value) > 100:
        raise SettingsTransferError(f"Setting '{key}' exceeds maximum of 100 aliases.")
    taken_model_ids = _destination_reserved_alias_names(_VALIDATION_STUDIO_HOME.get())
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
            raise SettingsTransferError(f"Setting '{key}[{idx}].name' cannot be 'default'.")
        if clean_name.lower() in taken_model_ids:
            raise SettingsTransferError(
                f"Setting '{key}[{idx}].name' ('{clean_name}') conflicts with a reserved or existing model ID on this Studio installation."
            )
        if clean_name.lower() in seen:
            raise SettingsTransferError(f"Setting '{key}' defines duplicate alias '{clean_name}'.")
        seen.add(clean_name.lower())
        if not isinstance(model, str) or not model.strip() or len(model.strip()) > 512:
            raise SettingsTransferError(
                f"Setting '{key}[{idx}].model' must be a non-empty string (max 512 chars)."
            )
        if _is_local_path_reference(model):
            raise SettingsTransferError(
                f"Setting '{key}[{idx}].model' cannot reference a local filesystem path in portable settings."
            )
        if _is_external_connection_model_ref(model):
            if not _destination_has_external_connection(model, _VALIDATION_STUDIO_HOME.get()):
                raise SettingsTransferError(
                    f"Setting '{key}[{idx}].model' references saved connection model {model!r}, "
                    "which is not configured/enabled in destination Studio."
                )
        elif _is_connection_model_ref(model):
            raise SettingsTransferError(
                f"Setting '{key}[{idx}].model' references a non-portable connection model ({model!r})."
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
        not _is_strict_int(max_seq) or not (1 <= max_seq <= _MODEL_ALIAS_MAX_SEQ_LENGTH_CEILING)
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
    if "name" in value:
        name = value["name"]
        if not isinstance(name, str):
            raise SettingsTransferError(f"Setting '{key}.name' must be a string.")
        if _is_connection_model_ref(name) and not _destination_has_systemone_connection(
            name, _VALIDATION_STUDIO_HOME.get()
        ):
            raise SettingsTransferError(
                f"Setting '{key}.name' references saved connection model {name!r}, "
                "which is not configured/enabled for Decision API in destination Studio."
            )
    if "input_modalities" in value:
        modalities = value["input_modalities"]
        if not isinstance(modalities, list) or any(
            not isinstance(m, str) or m not in {"text", "image"} for m in modalities
        ):
            raise SettingsTransferError(
                f"Setting '{key}.input_modalities' must be a list of 'text' and/or 'image'."
            )
        if "text" not in modalities:
            raise SettingsTransferError(f"Setting '{key}.input_modalities' must include 'text'.")


_MAX_REASONING_BUDGET_MESSAGE_BYTES = 8192
_FLOAT32_MAX = 3.4028234663852886e38
_FLOAT32_MIN_NORMAL = 1.1754943508222875e-38


def _as_float32(value: float) -> float:
    import struct
    try:
        return struct.unpack("=f", struct.pack("=f", value))[0]
    except OverflowError:
        return math.copysign(math.inf, value)


def _validate_float32_tensor_split_weights(path: str, weights: list[float]) -> None:
    if any(not math.isfinite(w) or w < 0 for w in weights):
        raise SettingsTransferError(f"Setting '{path}' weights must be finite and non-negative.")
    if sum(weights) <= 0:
        raise SettingsTransferError(f"Setting '{path}' weights must have a positive total.")
    running = 0.0
    for weight in weights:
        share = _as_float32(weight)
        if not math.isfinite(share):
            raise SettingsTransferError(
                f"Setting '{path}' weights must fit in a 32-bit float (at most {_FLOAT32_MAX:g})."
            )
        if weight != 0 and share < _FLOAT32_MIN_NORMAL:
            raise SettingsTransferError(
                f"Setting '{path}' weights must be 0 or at least {_FLOAT32_MIN_NORMAL:g} "
                "(subnormal float32 values are rejected by llama-server)."
            )
        running = _as_float32(running + share)
        if not math.isfinite(running):
            raise SettingsTransferError(
                f"Setting '{path}' weights sum past the 32-bit float range."
            )


def _validate_reasoning_budget_message_value(path: str, value: str) -> None:
    if "\x00" in value:
        raise SettingsTransferError(f"Setting '{path}' cannot contain NUL characters.")
    try:
        encoded_size = len(value.encode("utf-8"))
    except UnicodeEncodeError as exc:
        raise SettingsTransferError(f"Setting '{path}' contains invalid Unicode.") from exc
    if encoded_size > _MAX_REASONING_BUDGET_MESSAGE_BYTES:
        raise SettingsTransferError(
            f"Setting '{path}' exceeds the {_MAX_REASONING_BUDGET_MESSAGE_BYTES}-byte UTF-8 limit."
        )


def _validate_known_llama_flag_value(
    path: str,
    flag: str,
    raw_value: str,
    *,
    n_parallel: int = 1,
) -> None:
    """Validate values of the known llama-server flags parsed by `llama_server_args.validate_extra_args`."""
    stripped = raw_value.strip()
    if flag in _LLAMA_CONTEXT_FLAGS:
        try:
            parsed = int(stripped)
        except ValueError as exc:
            raise SettingsTransferError(
                f"Setting '{path}' flag '{flag}' requires an integer context size."
            ) from exc
        if parsed < 0 or parsed > _MODEL_ALIAS_MAX_SEQ_LENGTH_CEILING:
            raise SettingsTransferError(
                f"Setting '{path}' flag '{flag}' context size must be between 0 and {_MODEL_ALIAS_MAX_SEQ_LENGTH_CEILING}."
            )
    elif flag in _LLAMA_CACHE_FLAGS:
        if stripped.lower() not in _MODEL_ALIAS_KV_CACHE_DTYPES:
            raise SettingsTransferError(
                f"Setting '{path}' flag '{flag}' has unsupported KV cache dtype {raw_value!r}."
            )
    elif flag in _LLAMA_SPLIT_MODE_FLAGS:
        if stripped.lower() not in _LLAMA_SPLIT_MODE_VALUES:
            raise SettingsTransferError(
                f"Setting '{path}' flag '{flag}' must be one of: none, layer, row, tensor."
            )
    elif flag in _LLAMA_GPU_LAYER_FLAGS:
        if stripped.lower() not in {"auto", "all"}:
            try:
                parsed = int(stripped)
            except ValueError as exc:
                raise SettingsTransferError(
                    f"Setting '{path}' flag '{flag}' must be 'auto', 'all', or an integer >= -1."
                ) from exc
            if parsed < -1:
                raise SettingsTransferError(f"Setting '{path}' flag '{flag}' must be >= -1.")
    elif flag in _LLAMA_TENSOR_SPLIT_FLAGS:
        parts = [p for p in re.split(r"[,/]+", stripped) if p.strip()]
        if not parts:
            raise SettingsTransferError(
                f"Setting '{path}' flag '{flag}' requires comma- or slash-separated weights."
            )
        try:
            weights = [float(p) for p in parts]
        except ValueError as exc:
            raise SettingsTransferError(
                f"Setting '{path}' flag '{flag}' requires numeric tensor-split weights."
            ) from exc
        _validate_float32_tensor_split_weights(f"{path} flag '{flag}'", weights)
    elif flag in _LLAMA_REASONING_BUDGET_FLAGS:
        try:
            parsed = int(stripped)
        except ValueError as exc:
            raise SettingsTransferError(
                f"Setting '{path}' flag '{flag}' requires an integer >= -1."
            ) from exc
        if parsed < -1 or parsed > 2_147_483_647:
            raise SettingsTransferError(
                f"Setting '{path}' flag '{flag}' must be between -1 and 2147483647."
            )
    elif flag in _LLAMA_REASONING_BUDGET_MESSAGE_FLAGS:
        _validate_reasoning_budget_message_value(f"{path} flag '{flag}'", raw_value)
    elif flag in _LLAMA_BATCH_FLAGS:
        try:
            parsed = int(stripped)
        except ValueError as exc:
            raise SettingsTransferError(
                f"Setting '{path}' flag '{flag}' requires an integer batch size."
            ) from exc
        floor = max(2, int(n_parallel or 1))
        if parsed < floor:
            raise SettingsTransferError(
                f"Setting '{path}' flag '{flag}' must be at least {floor} "
                f"for {max(1, int(n_parallel or 1))} parallel slot(s)."
            )


def _normalize_llama_flag_name(token: str) -> Optional[str]:
    """Mirror `llama_server_args._flag_name` (underscores, `=`, attached `-npN`, `.5`, `-`/`--`)."""
    stripped = token.strip()
    if not stripped.startswith("-") or stripped in {"-", "--"}:
        return None
    if len(stripped) >= 2 and (stripped[1].isdigit() or stripped[1] == "."):
        return None
    name = stripped.split("=", 1)[0].lower()
    if name.startswith("--"):
        name = name.replace("_", "-")
    if len(name) > 3 and name.startswith("-np"):
        suffix = name[3:]
        if suffix[0].isdigit() or (
            len(suffix) > 1 and suffix[0] in {"-", "+"} and suffix[1].isdigit()
        ):
            return "-np"
    return name


def _validate_llama_extra_args(
    path: str,
    args: Any,
    *,
    n_parallel: int = 1,
) -> None:
    """Mirror Studio's `llama_server_args.validate_extra_args` policy."""
    if not isinstance(args, list):
        raise SettingsTransferError(f"Setting '{path}' must be a list of strings.")
    if len(args) > _LLAMA_EXTRA_ARGS_MAX_TOKENS:
        raise SettingsTransferError(
            f"Setting '{path}' has too many arguments (max {_LLAMA_EXTRA_ARGS_MAX_TOKENS})."
        )
    max_bytes = _max_llama_extra_args_bytes()
    total_bytes = 0
    pending_values = 0
    pending_two_value = 0
    pending_validated_flag = ""
    current_flag = ""
    two_value_flag = ""
    for idx, raw in enumerate(args):
        if not isinstance(raw, str):
            raise SettingsTransferError(f"Setting '{path}[{idx}]' must be a string.")
        try:
            encoded = raw.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise SettingsTransferError(
                f"Setting '{path}[{idx}]' contains invalid UTF-8 characters."
            ) from exc
        total_bytes += len(encoded)
        if total_bytes > max_bytes:
            raise SettingsTransferError(f"Setting '{path}' exceeds max size of {max_bytes} bytes.")
        if any(ch == "\x00" or (ord(ch) < 32 and ch not in "\t\n") for ch in raw):
            raise SettingsTransferError(
                f"Setting '{path}[{idx}]' cannot contain control characters."
            )
        stripped = raw.strip()
        flag = _normalize_llama_flag_name(raw)
        if flag is not None:
            if pending_validated_flag:
                raise SettingsTransferError(
                    f"Setting '{path}' flag '{pending_validated_flag}' is missing its required value."
                )
            if flag in _LLAMA_EXTRA_ARGS_DENYLIST:
                raise SettingsTransferError(
                    f"Setting '{path}' contains Studio-managed llama-server flag '{flag}'."
                )
            if flag in _LLAMA_LOCAL_PATH_FLAGS:
                raise SettingsTransferError(
                    f"Setting '{path}' contains local-path llama-server flag '{flag}', which is not portable."
                )
            if raw != stripped:
                raise SettingsTransferError(
                    f"Setting '{path}[{idx}]' has surrounding spaces around flag '{flag}'."
                )
            if "=" in raw:
                raise SettingsTransferError(
                    f"Setting '{path}[{idx}]' must pass '{flag}' and its value as separate arguments."
                )
            if pending_two_value > 0:
                raise SettingsTransferError(
                    f"Setting '{path}' flag '{two_value_flag}' requires two values."
                )
            if flag in _LLAMA_TWO_VALUE_FLAGS:
                pending_values = 2
                pending_two_value = 2
            elif flag in _LLAMA_OPTIONAL_TWO_VALUE_FLAGS:
                pending_values = 2
                pending_two_value = 0
            else:
                pending_values = 1
                pending_two_value = 0
            two_value_flag = flag
            current_flag = flag
            pending_validated_flag = flag if flag in _LLAMA_VALUE_VALIDATED_FLAGS else ""
        else:
            if pending_values <= 0:
                raise SettingsTransferError(
                    f"Setting '{path}[{idx}]' has a bare value '{raw[:64]}' without a preceding flag."
                )
            if pending_validated_flag:
                _validate_known_llama_flag_value(
                    path, pending_validated_flag, raw, n_parallel = n_parallel
                )
                pending_validated_flag = ""
            if current_flag not in _LLAMA_NON_PATH_VALUE_FLAGS and _is_local_path_reference(raw):
                raise SettingsTransferError(
                    f"Setting '{path}[{idx}]' cannot reference a local filesystem path in portable settings."
                )
            pending_values -= 1
            if pending_two_value > 0:
                pending_two_value -= 1
            if pending_values == 0:
                current_flag = ""
    if pending_validated_flag:
        raise SettingsTransferError(
            f"Setting '{path}' flag '{pending_validated_flag}' is missing its required value."
        )
    if pending_two_value > 0:
        raise SettingsTransferError(
            f"Setting '{path}' flag '{two_value_flag}' requires two values."
        )
    if sys.platform == "win32":
        import subprocess

        serialized = len(subprocess.list2cmdline(args))
        budget = _WINDOWS_COMMAND_LIMIT - _WINDOWS_COMMAND_RESERVE
        if serialized > budget:
            raise SettingsTransferError(
                f"Setting '{path}' is too long for a Windows command line "
                f"({serialized} characters after quoting, limit {budget})."
            )


_SAMPLING_FIELD_BOUNDS: dict[str, tuple[float, float, bool]] = {
    "temperature": (0.0, 2.0, False),
    "top_p": (0.0, 1.0, False),
    "top_k": (-1, 100, True),
    "min_p": (0.0, 1.0, False),
    "repetition_penalty": (1.0, 2.0, False),
    "presence_penalty": (0.0, 2.0, False),
}


def _v_model_sampling_defaults(key: str, value: Any) -> None:
    if not isinstance(value, dict):
        raise SettingsTransferError(f"Setting '{key}' must be a mapping.")
    for model_id, sampling in value.items():
        if not isinstance(model_id, str) or not model_id.strip():
            raise SettingsTransferError(f"Setting '{key}' keys must be non-empty model ids.")
        if _is_local_path_reference(model_id):
            raise SettingsTransferError(
                f"Setting '{key}' key {model_id!r} cannot reference a local filesystem path in portable settings."
            )
        if _is_external_connection_model_ref(model_id) and not _destination_has_external_connection(
            model_id, _VALIDATION_STUDIO_HOME.get()
        ):
            raise SettingsTransferError(
                f"Setting '{key}' key {model_id!r} references a saved connection not configured/enabled in destination Studio."
            )
        if not isinstance(sampling, dict):
            raise SettingsTransferError(f"Setting '{key}.{model_id}' must be a mapping.")
        for field_name, field_val in sampling.items():
            if field_name not in _SAMPLING_FIELD_BOUNDS:
                raise SettingsTransferError(
                    f"Setting '{key}.{model_id}' has unsupported sampling field '{field_name}'."
                )
            if field_val is None:
                continue
            lo, hi, is_int = _SAMPLING_FIELD_BOUNDS[field_name]
            if is_int:
                if not _is_strict_int(field_val):
                    raise SettingsTransferError(
                        f"Setting '{key}.{model_id}.{field_name}' must be an integer in [{int(lo)}, {int(hi)}]."
                    )
                if not (lo <= field_val <= hi):
                    raise SettingsTransferError(
                        f"Setting '{key}.{model_id}.{field_name}' must be in [{int(lo)}, {int(hi)}]."
                    )
            else:
                if not _is_strict_number(field_val):
                    raise SettingsTransferError(
                        f"Setting '{key}.{model_id}.{field_name}' must be a number in [{lo}, {hi}]."
                    )
                numeric = _to_finite_float(f"{key}.{model_id}.{field_name}", field_val)
                if not (lo <= numeric <= hi):
                    raise SettingsTransferError(
                        f"Setting '{key}.{model_id}.{field_name}' must be in [{lo}, {hi}]."
                    )


def _v_auto_switch_overrides(key: str, value: Any) -> None:
    """Validate per-model launch overrides matching `normalize_model_override` & `LoadRequest`."""
    if not isinstance(value, dict):
        raise SettingsTransferError(f"Setting '{key}' must be a mapping.")
    for model_key, override in value.items():
        if not isinstance(model_key, str) or not model_key.strip() or len(model_key) > 1024:
            raise SettingsTransferError(
                f"Setting '{key}' model key must be a non-empty string (max 1024 chars)."
            )
        if _is_local_path_reference(model_key):
            raise SettingsTransferError(
                f"Setting '{key}' key {model_key!r} cannot reference a local filesystem path in portable settings."
            )
        if _is_external_connection_model_ref(model_key) or _is_connection_model_ref(model_key):
            raise SettingsTransferError(
                f"Setting '{key}' key {model_key!r} cannot target a connection model in local launch overrides."
            )
        if not isinstance(override, dict):
            raise SettingsTransferError(f"Setting '{key}.{model_key}' must be a mapping.")
        unknown = sorted(k for k in override if k not in _OVERRIDE_ALLOWED_KEYS)
        if unknown:
            raise SettingsTransferError(
                f"Setting '{key}.{model_key}' has unknown override field(s): {', '.join(unknown)}."
            )
        base = f"{key}.{model_key}"
        _check_opt_enum(f"{base}.engine", override.get("engine"), frozenset({"vllm", "sglang"}))
        _check_opt_enum(
            f"{base}.engine_parallelism",
            override.get("engine_parallelism"),
            frozenset({"tensor", "pipeline", "data"}),
        )
        _check_opt_enum(
            f"{base}.engine_precision",
            override.get("engine_precision"),
            frozenset({"auto", "bf16", "fp16", "int4", "int8", "fp8"}),
        )
        _check_opt_enum(
            f"{base}.engine_kv_cache_dtype",
            override.get("engine_kv_cache_dtype"),
            frozenset({"fp8"}),
        )
        _check_opt_int(
            f"{base}.engine_seed",
            override.get("engine_seed"),
            min_value = 0,
            max_value = 2**31 - 1,
        )
        _check_opt_number(
            f"{base}.engine_gpu_memory_utilization",
            override.get("engine_gpu_memory_utilization"),
            min_value = 0.05,
            max_value = 0.99,
        )
        _check_opt_int(f"{base}.n_parallel", override.get("n_parallel"), min_value = 1, max_value = 64)
        if override.get("llama_extra_args") is not None:
            _validate_llama_extra_args(
                f"{base}.llama_extra_args",
                override["llama_extra_args"],
                n_parallel = int(override.get("n_parallel") or 1),
            )
        for ctx_field in ("max_seq_length", "custom_context_length"):
            _check_opt_int(
                f"{base}.{ctx_field}",
                override.get(ctx_field),
                min_value = 1,
                max_value = _MODEL_ALIAS_MAX_SEQ_LENGTH_CEILING,
            )
        kv_dtype = override.get("kv_cache_dtype")
        if kv_dtype is not None and (
            not isinstance(kv_dtype, str)
            or kv_dtype.strip().lower() not in _MODEL_ALIAS_KV_CACHE_DTYPES
        ):
            raise SettingsTransferError(f"Setting '{base}.kv_cache_dtype' is invalid.")
        mlx_kv = override.get("mlx_kv_quant")
        if mlx_kv is not None and (
            not isinstance(mlx_kv, str) or mlx_kv.strip().lower() not in _OVERRIDE_MLX_KV_QUANT
        ):
            raise SettingsTransferError(f"Setting '{base}.mlx_kv_quant' is invalid.")
        mlx_kv_bits = override.get("mlx_kv_bits")
        if mlx_kv_bits is not None and (
            not _is_strict_int(mlx_kv_bits) or mlx_kv_bits not in _OVERRIDE_MLX_KV_BITS
        ):
            raise SettingsTransferError(
                f"Setting '{base}.mlx_kv_bits' must be one of: 2, 3, 4, 5, 6, 8."
            )
        spec_type = override.get("speculative_type")
        if spec_type is not None and (
            not isinstance(spec_type, str)
            or spec_type.strip().lower() not in _OVERRIDE_SPECULATIVE_TYPES
        ):
            raise SettingsTransferError(f"Setting '{base}.speculative_type' is invalid.")
        _check_opt_int(
            f"{base}.spec_draft_n_max",
            override.get("spec_draft_n_max"),
            min_value = 1,
            max_value = 16,
        )
        _check_opt_str(
            f"{base}.spec_draft_model",
            override.get("spec_draft_model"),
            min_length = 1,
            max_length = 1024,
        )
        draft_model = override.get("spec_draft_model")
        if isinstance(draft_model, str) and (
            _is_local_path_reference(draft_model) or not _is_valid_hub_repo_id(draft_model)
        ):
            raise SettingsTransferError(
                f"Setting '{base}.spec_draft_model' must be a portable Hub 'owner/repo' ID, not a local path."
            )
        spec_cache = override.get("spec_draft_cache_type")
        if spec_cache is not None and (
            not isinstance(spec_cache, str)
            or spec_cache.strip().lower() not in _MODEL_ALIAS_KV_CACHE_DTYPES
        ):
            raise SettingsTransferError(f"Setting '{base}.spec_draft_cache_type' is invalid.")
        _check_opt_int(f"{base}.n_parallel", override.get("n_parallel"), min_value = 1, max_value = 64)
        _check_opt_int(
            f"{base}.reasoning_budget",
            override.get("reasoning_budget"),
            min_value = -1,
            max_value = 2_147_483_647,
        )
        rbm = override.get("reasoning_budget_message")
        if rbm is not None:
            if not isinstance(rbm, str):
                raise SettingsTransferError(
                    f"Setting '{base}.reasoning_budget_message' must be a string or null."
                )
            _validate_reasoning_budget_message_value(f"{base}.reasoning_budget_message", rbm)
        for batch_field in ("n_batch", "n_ubatch"):
            _check_opt_int(
                f"{base}.{batch_field}",
                override.get(batch_field),
                min_value = 1,
                max_value = 65536,
            )
        load_mode = override.get("load_mode")
        if load_mode is not None and (
            not isinstance(load_mode, str) or load_mode.strip().lower() not in _OVERRIDE_LOAD_MODES
        ):
            raise SettingsTransferError(f"Setting '{base}.load_mode' is invalid.")
        engram = override.get("engram_precision")
        if engram is not None and (
            not isinstance(engram, str)
            or not _OVERRIDE_ENGRAM_PRECISION_RE.fullmatch(engram.strip())
        ):
            raise SettingsTransferError(f"Setting '{base}.engram_precision' is invalid.")
        _check_opt_int(
            f"{base}.ctx_checkpoints", override.get("ctx_checkpoints"), min_value = 0, max_value = 256
        )
        _check_opt_int(
            f"{base}.cache_ram", override.get("cache_ram"), min_value = -1, max_value = 1024 * 1024
        )
        for bool_field in (
            "tensor_parallel",
            "mlx_int8_prefill",
            "mlx_ane_prefill",
            "mlx_fast_verify",
            "mlx_preserve_dtype",
            "load_in_4bit",
            "disable_vision",
        ):
            _check_opt_bool(f"{base}.{bool_field}", override.get(bool_field))
        _check_opt_enum(
            f"{base}.npu_power_mode", override.get("npu_power_mode"), _OVERRIDE_NPU_POWER_MODES
        )
        _check_opt_int(
            f"{base}.npu_prefill_chunk_len",
            override.get("npu_prefill_chunk_len"),
            min_value = 1,
            max_value = 1048576,
        )
        _check_opt_int(
            f"{base}.npu_img_pre_resize",
            override.get("npu_img_pre_resize"),
            min_value = 0,
            max_value = 4,
        )
        for offload_field in ("mlx_ple_offload", "mlx_expert_offload"):
            offload_val = override.get(offload_field)
            if offload_val is not None:
                valid_offload = isinstance(offload_val, str) and offload_val == "off"
                if not valid_offload and _is_strict_number(offload_val):
                    numeric = _to_finite_float(f"{base}.{offload_field}", offload_val)
                    valid_offload = 0 < numeric <= 1.0
                if not valid_offload:
                    raise SettingsTransferError(
                        f"Setting '{base}.{offload_field}' must be 'off' or a number in (0, 1]."
                    )
        template = override.get("chat_template_override")
        if template is not None:
            if (
                not isinstance(template, str)
                or len(template.encode("utf-8")) > _OVERRIDE_MAX_CHAT_TEMPLATE_BYTES
            ):
                raise SettingsTransferError(
                    f"Setting '{base}.chat_template_override' must be a string <= {_OVERRIDE_MAX_CHAT_TEMPLATE_BYTES} bytes."
                )
        gpu_mem_mode = override.get("gpu_memory_mode")
        if gpu_mem_mode is not None and (
            not isinstance(gpu_mem_mode, str)
            or gpu_mem_mode.strip().lower() not in _OVERRIDE_GPU_MEMORY_MODES
        ):
            raise SettingsTransferError(f"Setting '{base}.gpu_memory_mode' is invalid.")
        _check_opt_int(
            f"{base}.gpu_layers", override.get("gpu_layers"), min_value = 0, max_value = 2**31 - 1
        )
        _check_opt_int(f"{base}.n_cpu_moe", override.get("n_cpu_moe"), min_value = 1, max_value = 1024)
        gpu_ids = override.get("gpu_ids")
        if gpu_ids is not None:
            if (
                not isinstance(gpu_ids, list)
                or not gpu_ids
                or any(not _is_strict_int(g) or not (0 <= g <= 1024) for g in gpu_ids)
                or len(set(gpu_ids)) != len(gpu_ids)
            ):
                raise SettingsTransferError(
                    f"Setting '{base}.gpu_ids' must be a non-empty list of unique GPU indices (0..1024)."
                )
        gpu_kind = override.get("gpu_index_kind")
        if gpu_kind is not None and (
            not isinstance(gpu_kind, str)
            or gpu_kind.strip().lower() not in _OVERRIDE_GPU_INDEX_KINDS
        ):
            raise SettingsTransferError(f"Setting '{base}.gpu_index_kind' is invalid.")
        tensor_split = override.get("tensor_split")
        if tensor_split is not None:
            if (
                not isinstance(tensor_split, list)
                or not isinstance(gpu_ids, list)
                or len(gpu_ids) < 2
                or len(tensor_split) != len(gpu_ids)
                or any(not _is_strict_number(v) for v in tensor_split)
            ):
                raise SettingsTransferError(
                    f"Setting '{base}.tensor_split' must be non-negative weights matching gpu_ids."
                )
            weights = [
                _to_finite_float(f"{base}.tensor_split[{idx}]", v)
                for idx, v in enumerate(tensor_split)
            ]
            _validate_float32_tensor_split_weights(f"{base}.tensor_split", weights)


_RAG_EMBEDDING_BACKENDS = ("llama", "llama-server", "sentence-transformers", "connection")
_RAG_EMBEDDING_BACKEND_SET = frozenset(_RAG_EMBEDDING_BACKENDS)
_RAG_RESOLUTION_ALLOWED_KEYS = frozenset(
    {"model", "gguf_repo", "backend", "download_pending", "gguf_files"}
)
_SYSTEMONE_CATALOG_MODELS = frozenset(
    {
        "laya-multilingual",
        "laya-english",
        "laya-typed-decisions",
        "clef-flash",
        "clef",
        "clef-omni",
        "kev-0.8b",
        "kev-4b",
        "kev-9b",
        "lev",
        "bespoke-nimble-9b-v3",
        "openjev",
        "laya-gguf",
        "julia-1",
        "d1-omni-600m",
        "d1-2b",
        "d1-omni-2b",
        "d1-3b",
        "decider-2b",
    }
)
_SYSTEMONE_FINE_TUNE_PREFIXES = ("laya-ft:", "clef-ft:")


_SYSTEMONE_DECISIONS_ONLY_PROVIDER_TYPES = frozenset({"typesafe", "liquid"})


def _is_connection_model_ref(value: Any) -> bool:
    return isinstance(value, str) and value.strip().lower().startswith("connection:")


def _is_external_connection_model_ref(value: Any) -> bool:
    return isinstance(value, str) and value.strip().lower().startswith("external::")


def _destination_has_external_connection(model_ref: str, studio_home: Optional[Path]) -> bool:
    if not _is_external_connection_model_ref(model_ref):
        return False
    provider_id, sep, encoded = model_ref.strip()[len("external::") :].partition("::")
    provider_id = provider_id.strip()
    if not (sep and provider_id and encoded.strip()):
        return False
    return any(p["id"] == provider_id for p in _read_enabled_studio_providers(studio_home))


def _read_enabled_studio_providers(studio_home: Optional[Path]) -> list[dict[str, Any]]:
    """Return enabled provider rows from `<studio_home>/studio.db` `llm_providers`."""
    if studio_home is None:
        return []
    db_path = studio_settings_db_path(studio_home)
    try:
        st = os.stat(db_path)
    except OSError:
        return []
    if not stat.S_ISREG(st.st_mode):
        return []
    conn = sqlite3.connect(str(db_path), timeout = 5.0)
    try:
        table_exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'llm_providers'"
        ).fetchone()
        if table_exists is None:
            return []
        cols = {row[1] for row in conn.execute("PRAGMA table_info(llm_providers)").fetchall()}
        if "id" not in cols or "display_name" not in cols:
            return []
        select_cols = ["id", "display_name"]
        for opt_col in ("provider_type", "api_type", "models_json"):
            select_cols.append(opt_col if opt_col in cols else f"NULL AS {opt_col}")
        where_clause = " WHERE is_enabled != 0" if "is_enabled" in cols else ""
        rows = conn.execute(
            f"SELECT {', '.join(select_cols)} FROM llm_providers{where_clause}"
        ).fetchall()
        providers: list[dict[str, Any]] = []
        for row in rows:
            raw_models = row[4]
            models: list[str] = []
            if isinstance(raw_models, str) and raw_models:
                try:
                    parsed_models = json.loads(raw_models)
                except (TypeError, ValueError):
                    parsed_models = []
                if isinstance(parsed_models, list):
                    models = [str(m).strip() for m in parsed_models if str(m).strip()]
            providers.append(
                {
                    "id": str(row[0] or "").strip(),
                    "display_name": str(row[1] or "").strip(),
                    "provider_type": str(row[2] or "").strip(),
                    "api_type": str(row[3] or "").strip() if row[3] is not None else "",
                    "models": models,
                }
            )
        return providers
    except sqlite3.Error:
        return []
    finally:
        conn.close()


def _is_valid_systemone_connection(value: str) -> bool:
    if not value.startswith("connection:"):
        return False
    provider_id, sep, model = value[len("connection:") :].partition(":")
    return bool(
        sep and provider_id.strip() and model.strip() and not _is_local_path_reference(model)
    )


def _destination_has_systemone_connection(model_ref: str, studio_home: Optional[Path]) -> bool:
    if not _is_valid_systemone_connection(model_ref):
        return False
    provider_id, _, model = model_ref[len("connection:") :].partition(":")
    provider_id = provider_id.strip()
    model = model.strip()
    for provider in _read_enabled_studio_providers(studio_home):
        if provider["id"] != provider_id:
            continue
        is_decision_provider = provider[
            "provider_type"
        ] in _SYSTEMONE_DECISIONS_ONLY_PROVIDER_TYPES or (
            provider["provider_type"] == "custom" and provider["api_type"] == "systemone"
        )
        if is_decision_provider and model in provider["models"]:
            return True
    return False


def _v_systemone_model(key: str, value: Any) -> None:
    if not isinstance(value, str) or not value.strip() or any(ord(ch) < 32 for ch in value):
        raise SettingsTransferError(f"Setting '{key}' must be a non-empty SystemOne model ID.")
    if value in _SYSTEMONE_CATALOG_MODELS:
        return
    if _is_valid_systemone_connection(value):
        if _destination_has_systemone_connection(value, _VALIDATION_STUDIO_HOME.get()):
            return
        raise SettingsTransferError(
            f"Setting '{key}' references saved connection model {value!r}, which is not configured/enabled in destination Studio."
        )
    if value.startswith(_SYSTEMONE_FINE_TUNE_PREFIXES):
        folder_name = value.partition(":")[2]
        studio_home = _VALIDATION_STUDIO_HOME.get()
        if (
            folder_name
            and "/" not in folder_name
            and "\\" not in folder_name
            and ".." not in folder_name
            and studio_home is not None
            and (studio_home / "outputs" / folder_name).is_dir()
        ):
            return
        raise SettingsTransferError(
            f"Setting '{key}' references local SystemOne fine-tune {value!r}, which is not present in Studio outputs."
        )
    raise SettingsTransferError(
        f"Setting '{key}' has unsupported SystemOne model {value!r}; "
        "expected a catalog checkpoint or 'connection:<provider_id>:<model>'."
    )


def _v_rag_embedding_model(key: str, value: Any) -> None:
    if _is_connection_model_ref(value):
        raise SettingsTransferError(
            f"Setting '{key}' references connection-backed RAG model {value!r}; "
            "connection-backed embedding models require live endpoint verification and must be configured in Studio Settings."
        )
    _v_portable_model_ref(allow_none = True, max_length = 512)(key, value)


def _v_rag_embedding_backend(key: str, value: Any) -> None:
    _v_enum(_RAG_EMBEDDING_BACKENDS, allow_none = True, allow_empty = True)(key, value)
    if value == "connection":
        raise SettingsTransferError(
            f"Setting '{key}' uses backend 'connection'; connection-backed embedding models "
            "require live endpoint verification and must be configured in Studio Settings."
        )


def _is_safe_repo_relative_path(filename: Any) -> bool:
    """Return True for a safe repo-relative POSIX path like `model.gguf` or `Q8_0/model.gguf`."""
    if not isinstance(filename, str):
        return False
    stripped = filename.strip()
    if (
        not stripped
        or stripped != filename
        or len(stripped) > 512
        or any(ord(ch) < 32 for ch in filename)
        or "\\" in filename
        or filename.startswith("/")
        or filename.endswith("/")
    ):
        return False
    if len(filename) >= 2 and filename[0].isalpha() and filename[1] == ":":
        return False
    rel = PurePosixPath(filename)
    if rel.is_absolute() or not rel.parts:
        return False
    return all(part not in ("", ".", "..") for part in filename.split("/"))


def _v_rag_embedding_resolution(key: str, value: Any) -> None:
    if value is None:
        return
    if not isinstance(value, dict):
        raise SettingsTransferError(f"Setting '{key}' must be a mapping or null.")
    unknown = sorted(k for k in value if k not in _RAG_RESOLUTION_ALLOWED_KEYS)
    if unknown:
        raise SettingsTransferError(
            f"Setting '{key}' has unsupported key(s): {', '.join(unknown)}."
        )
    pending = value.get("download_pending")
    if pending is not None and not isinstance(pending, bool):
        raise SettingsTransferError(f"Setting '{key}.download_pending' must be a boolean or null.")
    if pending is True:
        raise SettingsTransferError(
            f"Setting '{key}.download_pending' cannot be true in portable imports."
        )
    model = value.get("model")
    if (
        not isinstance(model, str)
        or not model.strip()
        or len(model.strip()) > 512
        or any(ord(ch) < 32 for ch in model)
        or _is_local_path_reference(model)
        or _is_external_connection_model_ref(model)
    ):
        raise SettingsTransferError(
            f"Setting '{key}.model' must be a portable embedding model ID (max 512 chars)."
        )
    gguf_repo = value.get("gguf_repo")
    if gguf_repo is not None:
        if (
            not isinstance(gguf_repo, str)
            or not gguf_repo.strip()
            or len(gguf_repo.strip()) > 512
            or any(ord(ch) < 32 for ch in gguf_repo)
            or _is_local_path_reference(gguf_repo)
            or _is_external_connection_model_ref(gguf_repo)
            or _is_connection_model_ref(gguf_repo)
        ):
            raise SettingsTransferError(
                f"Setting '{key}.gguf_repo' must be a portable GGUF repo ID or null."
            )
    backend = value.get("backend")
    if backend is not None and backend != "":
        if not isinstance(backend, str) or backend not in _RAG_EMBEDDING_BACKEND_SET:
            raise SettingsTransferError(
                f"Setting '{key}.backend' must be one of: {', '.join(_RAG_EMBEDDING_BACKENDS)}."
            )
    if _is_connection_model_ref(model) or backend == "connection":
        raise SettingsTransferError(
            f"Setting '{key}' references a connection-backed RAG model; "
            "connection-backed embedding models require live endpoint verification and must be configured in Studio Settings."
        )
    gguf_files = value.get("gguf_files")
    if gguf_files is not None:
        if not isinstance(gguf_files, list):
            raise SettingsTransferError(
                f"Setting '{key}.gguf_files' must be a list of filenames or null."
            )
        for idx, filename in enumerate(gguf_files):
            if not _is_safe_repo_relative_path(filename):
                raise SettingsTransferError(
                    f"Setting '{key}.gguf_files[{idx}]' must be a repo-relative filename."
                )


def _v_hub_endpoint(key: str, value: Any) -> None:
    _validate_hub_endpoint(value, key = key)


def _check_opt_bool(path: str, value: Any) -> None:
    if value is not None and not isinstance(value, bool):
        raise SettingsTransferError(f"Setting '{path}' must be a boolean or null.")


def _check_opt_int(
    path: str,
    value: Any,
    *,
    min_value: Optional[int] = None,
    max_value: Optional[int] = None,
) -> None:
    if value is None:
        return
    if not _is_strict_int(value):
        raise SettingsTransferError(f"Setting '{path}' must be an integer or null.")
    if min_value is not None and value < min_value:
        raise SettingsTransferError(f"Setting '{path}' must be >= {min_value}.")
    if max_value is not None and value > max_value:
        raise SettingsTransferError(f"Setting '{path}' must be <= {max_value}.")


def _check_opt_number(
    path: str,
    value: Any,
    *,
    min_value: Optional[float] = None,
    max_value: Optional[float] = None,
) -> None:
    if value is None:
        return
    if not _is_strict_number(value):
        raise SettingsTransferError(f"Setting '{path}' must be a number or null.")
    numeric = _to_finite_float(path, value)
    if min_value is not None and numeric < min_value:
        raise SettingsTransferError(f"Setting '{path}' must be >= {min_value}.")
    if max_value is not None and numeric > max_value:
        raise SettingsTransferError(f"Setting '{path}' must be <= {max_value}.")


def _check_opt_enum(path: str, value: Any, allowed: frozenset[str]) -> None:
    if value is None:
        return
    if not isinstance(value, str) or value not in allowed:
        raise SettingsTransferError(
            f"Setting '{path}' must be one of: {', '.join(sorted(allowed))}."
        )


def _check_opt_str(
    path: str,
    value: Any,
    *,
    min_length: int = 0,
    max_length: Optional[int] = None,
    required: bool = False,
) -> None:
    if value is None:
        if required:
            raise SettingsTransferError(f"Setting '{path}' must be a string.")
        return
    if not isinstance(value, str):
        raise SettingsTransferError(f"Setting '{path}' must be a string.")
    if len(value) < min_length:
        raise SettingsTransferError(f"Setting '{path}' must be at least {min_length} character(s).")
    if max_length is not None and len(value) > max_length:
        raise SettingsTransferError(f"Setting '{path}' exceeds max length {max_length}.")


def _check_opt_str_list(path: str, value: Any, *, max_items: int, max_item_length: int) -> None:
    if value is None:
        return
    if not isinstance(value, list):
        raise SettingsTransferError(f"Setting '{path}' must be a list of strings or null.")
    if len(value) > max_items:
        raise SettingsTransferError(f"Setting '{path}' exceeds max length {max_items}.")
    for idx, item in enumerate(value):
        if not isinstance(item, str) or len(item) > max_item_length:
            raise SettingsTransferError(
                f"Setting '{path}[{idx}]' must be a string of at most {max_item_length} characters."
            )


def _v_client_preferences(key: str, value: Any) -> None:
    """Validate nested fields matching `ClientPreferencesResponse` in Studio backend."""
    if not isinstance(value, dict):
        raise SettingsTransferError(f"Setting '{key}' must be a mapping.")

    _check_opt_int(
        f"{key}.interfaceScale", value.get("interfaceScale"), min_value = 50, max_value = 200
    )
    _check_opt_enum(
        f"{key}.timeFormat", value.get("timeFormat"), frozenset({"system", "12h", "24h"})
    )
    _check_opt_bool(f"{key}.spellcheck", value.get("spellcheck"))
    _check_opt_int(f"{key}.updatedAt", value.get("updatedAt"))
    if "saved" in value and not isinstance(value["saved"], bool):
        raise SettingsTransferError(f"Setting '{key}.saved' must be a boolean.")

    browser = value.get("browser")
    if browser is not None:
        if not isinstance(browser, dict):
            raise SettingsTransferError(f"Setting '{key}.browser' must be a mapping or null.")
        for field_name in (
            "openLinksInBrowser",
            "openFilesInBrowser",
            "showFullUrl",
            "showBookmarkEditor",
            "switchToNewTabs",
            "showSuggestedSites",
            "showRecentPages",
            "saveHistory",
            "saveDownloadHistory",
            "askWhereToSave",
            "askBeforeDownloading",
            "askBeforeProgramDownloads",
        ):
            _check_opt_bool(f"{key}.browser.{field_name}", browser.get(field_name))
        _check_opt_enum(
            f"{key}.browser.searchEngine",
            browser.get("searchEngine"),
            frozenset({"duckduckgo", "google", "bing", "brave"}),
        )
        _check_opt_enum(
            f"{key}.browser.bookmarksToolbar",
            browser.get("bookmarksToolbar"),
            frozenset({"always", "newtab", "never"}),
        )
        _check_opt_str_list(
            f"{key}.browser.hiddenSuggestions",
            browser.get("hiddenSuggestions"),
            max_items = 500,
            max_item_length = 253,
        )
        _check_opt_number(
            f"{key}.browser.defaultZoom",
            browser.get("defaultZoom"),
            min_value = 0.25,
            max_value = 5.0,
        )
        _check_opt_int(
            f"{key}.browser.historyRetentionDays",
            browser.get("historyRetentionDays"),
            min_value = 0,
            max_value = 3650,
        )
        _check_opt_enum(
            f"{key}.browser.annotationScreenshots",
            browser.get("annotationScreenshots"),
            frozenset({"always", "never"}),
        )

    chat = value.get("chat")
    if chat is not None:
        if not isinstance(chat, dict):
            raise SettingsTransferError(f"Setting '{key}.chat' must be a mapping or null.")
        for field_name in (
            "shareComposerDraft",
            "plainTextComposer",
            "showContextWindowUsage",
            "confirmDeleteChats",
            "alwaysDeleteChatFiles",
            "showResponseModel",
            "showLinkPreviews",
            "showReplyTimes",
            "showGenerationDetails",
            "showInlineEditResponse",
            "foldToolActivityIntoThinking",
            "autoScrollWhileGenerating",
            "showTurnNavigation",
            "richTextPaste",
        ):
            _check_opt_bool(f"{key}.chat.{field_name}", chat.get(field_name))
        _check_opt_enum(
            f"{key}.chat.sendShortcut",
            chat.get("sendShortcut"),
            frozenset({"enter", "mod-enter-multiline", "mod-enter"}),
        )
        _check_opt_enum(
            f"{key}.chat.followUpBehavior",
            chat.get("followUpBehavior"),
            frozenset({"queue", "steer"}),
        )
        _check_opt_enum(
            f"{key}.chat.thinkingVisibility",
            chat.get("thinkingVisibility"),
            _CLIENT_DISPLAY_VISIBILITIES,
        )
        _check_opt_enum(
            f"{key}.chat.toolVisibility",
            chat.get("toolVisibility"),
            _CLIENT_DISPLAY_VISIBILITIES,
        )
        pasted_min = chat.get("pastedTextMinChars")
        if pasted_min is not None and (
            not _is_strict_int(pasted_min) or pasted_min not in _CLIENT_PASTED_TEXT_MIN_CHARS
        ):
            raise SettingsTransferError(
                f"Setting '{key}.chat.pastedTextMinChars' must be one of: 0, 2000, 4000, 8000, 16000."
            )
        _check_opt_int(
            f"{key}.chat.newChatComposerPosition",
            chat.get("newChatComposerPosition"),
            min_value = 0,
            max_value = 100,
        )
        _check_opt_enum(
            f"{key}.chat.generationStatsUpdates",
            chat.get("generationStatsUpdates"),
            frozenset({"settled", "realtime"}),
        )

    plus_menu = value.get("plusMenu")
    if plus_menu is not None:
        if not isinstance(plus_menu, dict):
            raise SettingsTransferError(f"Setting '{key}.plusMenu' must be a mapping or null.")
        pins = plus_menu.get("pins")
        if pins is not None:
            if not isinstance(pins, dict) or len(pins) > 64:
                raise SettingsTransferError(
                    f"Setting '{key}.plusMenu.pins' must be a mapping of at most 64 items."
                )
            for pin_id, pin_val in pins.items():
                if not isinstance(pin_id, str) or len(pin_id) > 64 or not isinstance(pin_val, bool):
                    raise SettingsTransferError(
                        f"Setting '{key}.plusMenu.pins.{pin_id}' must map a <=64-char id to a boolean."
                    )
        _check_opt_str_list(
            f"{key}.plusMenu.order", plus_menu.get("order"), max_items = 64, max_item_length = 64
        )
        _check_opt_str_list(
            f"{key}.plusMenu.pinnedPromptIds",
            plus_menu.get("pinnedPromptIds"),
            max_items = 500,
            max_item_length = 256,
        )
        _check_opt_str_list(
            f"{key}.plusMenu.pinnedListIds",
            plus_menu.get("pinnedListIds"),
            max_items = 500,
            max_item_length = 256,
        )

    material = value.get("material")
    if material is not None:
        if not isinstance(material, dict):
            raise SettingsTransferError(f"Setting '{key}.material' must be a mapping or null.")
        _check_opt_enum(
            f"{key}.material.material",
            material.get("material"),
            _CLIENT_GLASS_MATERIALS | {"solid"},
        )
        _check_opt_enum(
            f"{key}.material.style",
            material.get("style"),
            _CLIENT_GLASS_MATERIALS,
        )
        _check_opt_bool(f"{key}.material.menus", material.get("menus"))
        strength = material.get("strength")
        if strength is not None:
            if not isinstance(strength, dict):
                raise SettingsTransferError(
                    f"Setting '{key}.material.strength' must be a mapping or null."
                )
            _check_opt_int(
                f"{key}.material.strength.light", strength.get("light"), min_value = 0, max_value = 100
            )
            _check_opt_int(
                f"{key}.material.strength.dark", strength.get("dark"), min_value = 0, max_value = 100
            )
        _check_opt_enum(
            f"{key}.material.lens",
            material.get("lens"),
            frozenset({"off", "magnify", "shrink"}),
        )
        _check_opt_enum(
            f"{key}.material.scope",
            material.get("scope"),
            frozenset({"newChat", "chats", "all"}),
        )

    translate = value.get("translate")
    if translate is not None:
        if not isinstance(translate, dict):
            raise SettingsTransferError(f"Setting '{key}.translate' must be a mapping or null.")
        _check_opt_str(
            f"{key}.translate.modelId",
            translate.get("modelId"),
            min_length = 1,
            max_length = 64,
            required = True,
        )
        custom_model = translate.get("customModel")
        if custom_model is not None:
            if not isinstance(custom_model, dict):
                raise SettingsTransferError(
                    f"Setting '{key}.translate.customModel' must be a mapping or null."
                )
            _check_opt_str(
                f"{key}.translate.customModel.id",
                custom_model.get("id"),
                min_length = 1,
                max_length = 4096,
                required = True,
            )
            custom_id = custom_model.get("id")
            if isinstance(custom_id, str):
                if _is_local_path_reference(custom_id):
                    raise SettingsTransferError(
                        f"Setting '{key}.translate.customModel.id' cannot reference a local filesystem path in portable settings."
                    )
                if _is_external_connection_model_ref(custom_id) or _is_connection_model_ref(
                    custom_id
                ):
                    raise SettingsTransferError(
                        f"Setting '{key}.translate.customModel.id' cannot reference a connection model ({custom_id!r})."
                    )
            _check_opt_str(
                f"{key}.translate.customModel.name",
                custom_model.get("name"),
                max_length = 4096,
                required = True,
            )
            _check_opt_str(
                f"{key}.translate.customModel.variant",
                custom_model.get("variant"),
                max_length = 256,
            )
            _check_opt_int(
                f"{key}.translate.customModel.sizeBytes",
                custom_model.get("sizeBytes"),
                min_value = 0,
            )


def _is_bundled_avatar_url(value: str) -> bool:
    try:
        parsed = urlsplit(value)
    except ValueError:
        return False
    if parsed.scheme or parsed.netloc:
        return False
    path = unquote(parsed.path).lstrip("/")
    if ".." in path.split("/"):
        return False
    marker = "Sloth emojis/"
    if marker not in path:
        return False
    return path[path.index(marker) :].lower().endswith(".png")


def _check_font_name(path: str, value: str) -> None:
    if any(ch in _PERSONALIZATION_FONT_FORBIDDEN or ord(ch) < 0x20 for ch in value):
        raise SettingsTransferError(f"Setting '{path}' contains invalid font name characters.")


_PERSONALIZATION_PALETTES = frozenset(
    {
        "standard",
        "blueberry",
        "butterfly-pea",
        "cherry",
        "cinnamon",
        "cotton-candy",
        "dragon-fruit",
        "earl-grey",
        "espresso",
        "honey",
        "licorice",
        "macaron",
        "matcha",
        "mint",
        "neon-cyberpunk",
        "oat-milk",
        "peach",
        "pina-paraiso",
        "plum",
        "tangerine",
        "taro",
        "wasabi",
        "yuzu",
        "trick-or-treat",
    }
)
_PERSONALIZATION_GREETING_STYLES = frozenset({"text", "image"})
_PERSONALIZATION_GREETING_ICONS = frozenset({"sloth", "custom", "none"})


def _v_personalization(key: str, value: Any) -> None:
    """Validate nested fields matching `PersonalizationResponse` in Studio backend."""
    if not isinstance(value, dict):
        raise SettingsTransferError(f"Setting '{key}' must be a mapping.")

    if "version" in value and not _is_strict_int(value["version"]):
        raise SettingsTransferError(f"Setting '{key}.version' must be an integer.")
    for response_flag in (
        "saved",
        "customizationSaved",
        "chatWidthSaved",
        "sentAttachmentsSaved",
        "paletteSaved",
        "greetingSlothSaved",
        "greetingCustomSaved",
    ):
        if response_flag in value and not isinstance(value[response_flag], bool):
            raise SettingsTransferError(f"Setting '{key}.{response_flag}' must be a boolean.")

    if "profile" in value:
        profile = value["profile"]
        if not isinstance(profile, dict):
            raise SettingsTransferError(f"Setting '{key}.profile' must be a mapping.")
        if "displayName" in profile:
            _check_opt_str(
                f"{key}.profile.displayName", profile["displayName"], max_length = 200, required = True
            )
        if "nickname" in profile:
            _check_opt_str(
                f"{key}.profile.nickname", profile["nickname"], max_length = 200, required = True
            )
        avatar = profile.get("avatarDataUrl")
        if avatar is not None:
            _check_opt_str(
                f"{key}.profile.avatarDataUrl",
                avatar,
                max_length = _PERSONALIZATION_MAX_AVATAR_BYTES,
                required = True,
            )
            if (
                avatar
                and not avatar.startswith("data:image/")
                and not _is_bundled_avatar_url(avatar)
            ):
                raise SettingsTransferError(
                    f"Setting '{key}.profile.avatarDataUrl' must be an image data URL or bundled avatar."
                )
        if "avatarShape" in profile:
            _check_opt_enum(
                f"{key}.profile.avatarShape",
                profile["avatarShape"],
                frozenset({"circle", "rounded"}),
            )
            if profile["avatarShape"] is None:
                raise SettingsTransferError(
                    f"Setting '{key}.profile.avatarShape' must be 'circle' or 'rounded'."
                )
        if "showGreetingSloth" in profile and not isinstance(profile["showGreetingSloth"], bool):
            raise SettingsTransferError(
                f"Setting '{key}.profile.showGreetingSloth' must be a boolean."
            )
        if "greetingStyle" in profile:
            greeting_style = profile["greetingStyle"]
            if (
                not isinstance(greeting_style, str)
                or greeting_style not in _PERSONALIZATION_GREETING_STYLES
            ):
                raise SettingsTransferError(
                    f"Setting '{key}.profile.greetingStyle' must be one of: "
                    + ", ".join(sorted(_PERSONALIZATION_GREETING_STYLES))
                    + "."
                )
        if "greetingIcon" in profile:
            greeting_icon = profile["greetingIcon"]
            if (
                not isinstance(greeting_icon, str)
                or greeting_icon not in _PERSONALIZATION_GREETING_ICONS
            ):
                raise SettingsTransferError(
                    f"Setting '{key}.profile.greetingIcon' must be one of: "
                    + ", ".join(sorted(_PERSONALIZATION_GREETING_ICONS))
                    + "."
                )
        if "greetingText" in profile:
            _check_opt_str(
                f"{key}.profile.greetingText",
                profile["greetingText"],
                max_length = 100,
                required = True,
            )
        for field_name, max_len in (
            ("greetingIconDataUrl", _PERSONALIZATION_MAX_GREETING_ICON_BYTES),
            ("greetingImageDataUrl", _PERSONALIZATION_MAX_AVATAR_BYTES),
        ):
            data_url = profile.get(field_name)
            if data_url is not None:
                _check_opt_str(
                    f"{key}.profile.{field_name}", data_url, max_length = max_len, required = True
                )
                if not _PERSONALIZATION_GREETING_DATA_URL_RE.fullmatch(data_url):
                    raise SettingsTransferError(
                        f"Setting '{key}.profile.{field_name}' must be a base64 image data URL."
                    )

    if "appearance" in value:
        appearance = value["appearance"]
        if not isinstance(appearance, dict):
            raise SettingsTransferError(f"Setting '{key}.appearance' must be a mapping.")
        if "theme" in appearance:
            theme = appearance["theme"]
            if not isinstance(theme, str) or theme not in {"light", "dark", "system"}:
                raise SettingsTransferError(
                    f"Setting '{key}.appearance.theme' must be one of: dark, light, system."
                )
        if "palette" in appearance:
            palette = appearance["palette"]
            if not isinstance(palette, str) or palette not in _PERSONALIZATION_PALETTES:
                raise SettingsTransferError(
                    f"Setting '{key}.appearance.palette' has unsupported palette {palette!r}."
                )
        _check_opt_str(f"{key}.appearance.language", appearance.get("language"), max_length = 20)

        if "customization" in appearance:
            cust = appearance["customization"]
            if not isinstance(cust, dict):
                raise SettingsTransferError(
                    f"Setting '{key}.appearance.customization' must be a mapping."
                )
            if "colors" in cust:
                colors = cust["colors"]
                if not isinstance(colors, dict):
                    raise SettingsTransferError(
                        f"Setting '{key}.appearance.customization.colors' must be a mapping."
                    )
                for mode in ("light", "dark"):
                    if mode in colors:
                        mode_colors = colors[mode]
                        if not isinstance(mode_colors, dict):
                            raise SettingsTransferError(
                                f"Setting '{key}.appearance.customization.colors.{mode}' must be a mapping."
                            )
                        for slot in ("accent", "background", "foreground"):
                            color_val = mode_colors.get(slot)
                            if color_val is not None and (
                                not isinstance(color_val, str)
                                or not _PERSONALIZATION_HEX_COLOR_RE.fullmatch(color_val)
                            ):
                                raise SettingsTransferError(
                                    f"Setting '{key}.appearance.customization.colors.{mode}.{slot}' "
                                    "must be a #RRGGBB hex color or null."
                                )
            for font_field in ("uiFont", "headingFont", "chatFont", "codeFont"):
                font_val = cust.get(font_field)
                if font_val is not None:
                    _check_opt_str(
                        f"{key}.appearance.customization.{font_field}",
                        font_val,
                        max_length = 200,
                        required = True,
                    )
                    _check_font_name(f"{key}.appearance.customization.{font_field}", font_val)
            if "importedFonts" in cust:
                fonts = cust["importedFonts"]
                if not isinstance(fonts, list) or len(fonts) > 3:
                    raise SettingsTransferError(
                        f"Setting '{key}.appearance.customization.importedFonts' must be a list of at most 3 fonts."
                    )
                total_len = 0
                for idx, font in enumerate(fonts):
                    if not isinstance(font, dict):
                        raise SettingsTransferError(
                            f"Setting '{key}.appearance.customization.importedFonts[{idx}]' must be a mapping."
                        )
                    fname = font.get("name")
                    fdata = font.get("dataUrl")
                    _check_opt_str(
                        f"{key}.appearance.customization.importedFonts[{idx}].name",
                        fname,
                        min_length = 1,
                        max_length = 100,
                        required = True,
                    )
                    _check_font_name(
                        f"{key}.appearance.customization.importedFonts[{idx}].name", fname
                    )
                    _check_opt_str(
                        f"{key}.appearance.customization.importedFonts[{idx}].dataUrl",
                        fdata,
                        max_length = _PERSONALIZATION_MAX_FONT_DATA_URL_LEN,
                        required = True,
                    )
                    if not _PERSONALIZATION_FONT_DATA_URL_RE.fullmatch(fdata):
                        raise SettingsTransferError(
                            f"Setting '{key}.appearance.customization.importedFonts[{idx}].dataUrl' "
                            "must be a base64 font data URL."
                        )
                    total_len += len(fdata)
                if total_len > _PERSONALIZATION_MAX_TOTAL_FONT_DATA_URL_LEN:
                    raise SettingsTransferError(
                        f"Setting '{key}.appearance.customization.importedFonts' exceeds total size limit."
                    )
            _check_opt_int(
                f"{key}.appearance.customization.uiFontSize",
                cust.get("uiFontSize"),
                min_value = 12,
                max_value = 20,
            )
            _check_opt_int(
                f"{key}.appearance.customization.codeFontSize",
                cust.get("codeFontSize"),
                min_value = 10,
                max_value = 20,
            )
            if "chatWidth" in cust and (
                not isinstance(cust["chatWidth"], str)
                or cust["chatWidth"] not in {"standard", "wide", "full"}
            ):
                raise SettingsTransferError(
                    f"Setting '{key}.appearance.customization.chatWidth' must be standard, wide, or full."
                )
            if "sentAttachments" in cust and (
                not isinstance(cust["sentAttachments"], str)
                or cust["sentAttachments"] not in {"auto", "list", "chips"}
            ):
                raise SettingsTransferError(
                    f"Setting '{key}.appearance.customization.sentAttachments' must be auto, list, or chips."
                )
            if "contrast" in cust:
                if not _is_strict_int(cust["contrast"]) or not (0 <= cust["contrast"] <= 100):
                    raise SettingsTransferError(
                        f"Setting '{key}.appearance.customization.contrast' must be an integer 0..100."
                    )
            _check_opt_int(
                f"{key}.appearance.customization.composerOutline",
                cust.get("composerOutline"),
                min_value = 0,
                max_value = 100,
            )
            _check_opt_int(
                f"{key}.appearance.customization.elementOutline",
                cust.get("elementOutline"),
                min_value = 0,
                max_value = 100,
            )
            for bool_field in (
                "pointerCursors",
                "fontSmoothing",
                "codeLineNumbers",
                "codeWordWrap",
                "codeLigatures",
            ):
                if bool_field in cust and not isinstance(cust[bool_field], bool):
                    raise SettingsTransferError(
                        f"Setting '{key}.appearance.customization.{bool_field}' must be a boolean."
                    )
            if "reduceMotion" in cust and (
                not isinstance(cust["reduceMotion"], str)
                or cust["reduceMotion"] not in {"system", "on", "off"}
            ):
                raise SettingsTransferError(
                    f"Setting '{key}.appearance.customization.reduceMotion' must be system, on, or off."
                )
            if "sidebarMenu" in cust:
                menu = cust["sidebarMenu"]
                if not isinstance(menu, list) or len(menu) > 32:
                    raise SettingsTransferError(
                        f"Setting '{key}.appearance.customization.sidebarMenu' must be a list of <=32 items."
                    )
                for idx, item in enumerate(menu):
                    item_id = item.get("id") if isinstance(item, dict) else None
                    if (
                        not isinstance(item, dict)
                        or not isinstance(item_id, str)
                        or item_id not in _PERSONALIZATION_SIDEBAR_MENU_IDS
                        or ("visible" in item and not isinstance(item["visible"], bool))
                    ):
                        raise SettingsTransferError(
                            f"Setting '{key}.appearance.customization.sidebarMenu[{idx}]' is invalid."
                        )
            if "sidebarNav" in cust:
                nav = cust["sidebarNav"]
                if not isinstance(nav, list) or len(nav) > 48:
                    raise SettingsTransferError(
                        f"Setting '{key}.appearance.customization.sidebarNav' must be a list of <=48 items."
                    )
                for idx, item in enumerate(nav):
                    item_id = item.get("id") if isinstance(item, dict) else None
                    if (
                        not isinstance(item, dict)
                        or not isinstance(item_id, str)
                        or item_id not in _PERSONALIZATION_SIDEBAR_NAV_IDS
                        or ("pinned" in item and not isinstance(item["pinned"], bool))
                    ):
                        raise SettingsTransferError(
                            f"Setting '{key}.appearance.customization.sidebarNav[{idx}]' is invalid."
                        )
            nav_auto = cust.get("sidebarNavAuto")
            if nav_auto is not None:
                if (
                    not isinstance(nav_auto, list)
                    or len(nav_auto) > 48
                    or any(
                        not isinstance(item, str) or item not in _PERSONALIZATION_SIDEBAR_NAV_IDS
                        for item in nav_auto
                    )
                ):
                    raise SettingsTransferError(
                        f"Setting '{key}.appearance.customization.sidebarNavAuto' must be a list of valid sidebar nav ids."
                    )


_SETTING_VALIDATORS: dict[str, Callable[[str, Any], None]] = {
    # Portable: chat, memory, and UI preferences
    "chat_memory_enabled": _v_bool,
    "learned_memory_enabled": _v_bool,
    "chat_show_model_disclaimer": _v_bool,
    "include_current_date_in_prompt": _v_bool,
    "personalization": _v_personalization,
    "client_preferences": _v_client_preferences,
    "chat_image_swap": _v_bool,
    "chat_image_swap_model": _v_portable_model_ref(allow_none = True),
    # Portable: computer use preferences
    "computer_use_enabled": _v_bool,
    "computer_use_coordinates": _v_enum(("auto", "pixels", "grid")),
    "computer_use_allowed_apps": _v_str_list(
        max_items = 100, max_item_length = 80, non_empty_items = True
    ),
    "computer_use_blocked_apps": _v_str_list(
        max_items = 100, max_item_length = 80, non_empty_items = True
    ),
    # Portable: transfer, upload, and sandbox limits
    "download_speed_limit_mbps": _v_number(min_value = 0.0, allow_none = True),
    "download_transport_mode": _v_enum(("http", "xet", "auto")),
    "first_token_timeout_minutes": _v_int(min_value = 0, max_value = 10080),
    "max_upload_size_mb": _v_int(min_value = 1, max_value = 8192),
    "tool_result_max_chars": _v_int(min_value = 2000, max_value = 200000),
    "sandbox_file_size_limit_mb": _v_int(min_value = 1, max_value = 1024 * 1024),
    "sandbox_memory_limit_gb": _v_int(min_value = 1, max_value = 4096, allow_none = True),
    # Portable: RAG embedding model selection (non-device)
    "rag_embedding_model": _v_rag_embedding_model,
    "rag_embedding_gguf_repo": _v_portable_model_ref(allow_none = True, max_length = 512),
    "rag_embedding_backend": _v_rag_embedding_backend,
    "rag_embedding_resolution": _v_rag_embedding_resolution,
    "rag_embedding_pinned": _v_portable_pin_list(max_items = 512),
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
    "model_picker_pinned": _v_portable_pin_list(max_items = 512),
    "model_picker_pinned_connected": _v_str_list(
        allow_none = True, max_items = 512, non_empty_items = True
    ),
    "model_sampling_defaults": _v_model_sampling_defaults,
    "openai_api_model_aliases": _v_model_aliases,
    "openai_api_auto_switch_model": _v_bool,
    "openai_api_auto_download_model": _v_bool,
    "openai_api_auto_unload_idle_seconds": _v_int(min_value = 0),
    "openai_api_auto_unload_keep_kv": _v_bool,
    "openai_api_auto_unload_api_only": _v_bool,
    "openai_api_auto_switch_overrides": _v_auto_switch_overrides,
    "media_api_auto_switch_model": _v_bool,
    "media_auto_unload_idle_seconds": _v_int(min_value = 0),
    # Portable: SystemOne and helper model configuration
    "systemone_enabled": _v_bool,
    "systemone_model": _v_systemone_model,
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
    "hugging_face_cache_home": _v_abs_path(allow_none = True),
    "hugging_face_cache_history": _v_abs_path_list(max_items = 16),
    "hugging_face_download_homes": _v_abs_path_list(max_items = 64),
    "projects_home": _v_abs_path(allow_none = True),
    "projects_home_history": _v_abs_path_list(),
    "trusted_tool_folders": _v_abs_path_list(max_items = 32),
    "custom_llama_cpp_path": _v_abs_path(allow_none = True, max_length = 32767),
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


_MAX_JSON_NESTING_DEPTH = 64
_MAX_JSON_NODES = 100_000


def _find_secret_reason(
    value: Any,
    *,
    path: str = "",
    _seen: Optional[set[int]] = None,
    _budget: Optional[list[int]] = None,
) -> Optional[str]:
    """Return a description if a value contains secret-like keys or token-like strings."""
    budget = _budget if _budget is not None else [_MAX_JSON_NODES]
    budget[0] -= 1
    if budget[0] < 0:
        raise SettingsTransferError(
            f"Setting '{path or '<root>'}' exceeds maximum expanded size of {_MAX_JSON_NODES} nodes."
        )
    if isinstance(value, str):
        if _looks_like_secret_value(value):
            return f"secret/token-like value at '{path or '<root>'}'"
        return None
    if isinstance(value, (Mapping, list)):
        seen = _seen if _seen is not None else set()
        obj_id = id(value)
        if obj_id in seen:
            return None
        seen.add(obj_id)
        try:
            if isinstance(value, Mapping):
                for k, v in value.items():
                    key_str = str(k)
                    if _looks_like_secret_value(key_str):
                        return f"secret/token-like mapping key at '{path or '<root>'}'"
                    nested_path = f"{path}.{key_str}" if path else key_str
                    if _looks_like_secret_key(key_str):
                        return f"secret-like nested key '{nested_path}'"
                    reason = _find_secret_reason(v, path = nested_path, _seen = seen, _budget = budget)
                    if reason is not None:
                        return reason
                return None
            for idx, item in enumerate(value):
                nested_path = f"{path}[{idx}]"
                reason = _find_secret_reason(item, path = nested_path, _seen = seen, _budget = budget)
                if reason is not None:
                    return reason
            return None
        finally:
            seen.discard(obj_id)
    return None


def _validate_json_compatible(
    value: Any,
    *,
    path: str,
    _seen: Optional[set[int]] = None,
    _depth: int = 0,
    _budget: Optional[list[int]] = None,
) -> Any:
    """Validate and normalize values so they round-trip cleanly through SQLite JSON."""
    budget = _budget if _budget is not None else [_MAX_JSON_NODES]
    budget[0] -= 1
    if budget[0] < 0:
        raise SettingsTransferError(
            f"Setting '{path}' exceeds maximum expanded size of {_MAX_JSON_NODES} nodes."
        )
    if _depth > _MAX_JSON_NESTING_DEPTH:
        raise SettingsTransferError(
            f"Setting '{path}' exceeds maximum nesting depth of {_MAX_JSON_NESTING_DEPTH}."
        )
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, str):
        try:
            value.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise SettingsTransferError(
                f"Setting '{path}' contains invalid Unicode/surrogate characters."
            ) from exc
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise SettingsTransferError(
                f"Setting '{path}' contains a non-finite float value ({value!r}), which is not supported."
            )
        return value
    if isinstance(value, (list, Mapping)):
        seen = _seen if _seen is not None else set()
        obj_id = id(value)
        if obj_id in seen:
            raise SettingsTransferError(
                f"Setting '{path}' contains a cyclic reference, which is not supported."
            )
        seen.add(obj_id)
        try:
            if isinstance(value, list):
                return [
                    _validate_json_compatible(
                        item,
                        path = f"{path}[{idx}]",
                        _seen = seen,
                        _depth = _depth + 1,
                        _budget = budget,
                    )
                    for idx, item in enumerate(value)
                ]
            out: dict[str, Any] = {}
            for k, v in value.items():
                if not isinstance(k, str):
                    raise SettingsTransferError(
                        f"Setting '{path}' has non-string mapping key {k!r}; only string keys are supported."
                    )
                try:
                    k.encode("utf-8")
                except UnicodeEncodeError as exc:
                    raise SettingsTransferError(
                        f"Setting '{path}' contains a mapping key with invalid Unicode/surrogate characters."
                    ) from exc
                out[k] = _validate_json_compatible(
                    v,
                    path = f"{path}.{k}",
                    _seen = seen,
                    _depth = _depth + 1,
                    _budget = budget,
                )
            return out
        finally:
            seen.discard(obj_id)
    raise SettingsTransferError(
        f"Setting '{path}' has unsupported value type {type(value).__name__}; expected JSON-compatible values."
    )


def read_studio_settings(studio_home: Path) -> tuple[dict[str, Any], list[str], bool]:
    """Read all rows from `<studio_home>/studio.db`'s `app_settings` table.

    Returns `(settings_dict, warnings, db_exists)`. Never creates `studio.db`.
    """
    db_path = studio_settings_db_path(studio_home)
    try:
        st = os.stat(db_path)
    except FileNotFoundError:
        return {}, [], False
    if not stat.S_ISREG(st.st_mode):
        raise SettingsTransferError(f"Studio database path is not a regular file: {db_path}")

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
            except (TypeError, ValueError) as exc:
                warnings.append(f"Skipped unreadable JSON for setting '{key}': {exc}")
    finally:
        conn.close()
    return settings, warnings, True


_OMIT_SETTING = object()
_PORTABLE_MODEL_REF_KEYS = frozenset(
    {
        "chat_image_swap_model",
        "rag_embedding_model",
        "rag_embedding_gguf_repo",
        "systemone_model",
    }
)
_PORTABLE_PIN_LIST_KEYS = frozenset({"model_picker_pinned", "rag_embedding_pinned"})
_PORTABLE_MODEL_MAP_KEYS = frozenset(
    {"model_sampling_defaults", "openai_api_auto_switch_overrides"}
)


def _llama_extra_args_has_host_local_entry(
    extra_args: list[Any], *, studio_home: Optional[Path]
) -> bool:
    current_flag = ""
    for arg in extra_args:
        if not isinstance(arg, str):
            continue
        flag = _normalize_llama_flag_name(arg)
        if flag is not None:
            if flag in _LLAMA_LOCAL_PATH_FLAGS or flag in _LLAMA_HOST_LOCAL_DEVICE_FLAGS:
                return True
            current_flag = flag
        else:
            if current_flag not in _LLAMA_NON_PATH_VALUE_FLAGS and _is_local_path_reference(
                arg, studio_home = studio_home
            ):
                return True
            current_flag = ""
    return False


def _sanitize_portable_for_export(
    key: str,
    value: Any,
    warnings: list[str],
    *,
    studio_home: Optional[Path] = None,
) -> Any:
    """Strip local filesystem paths from portable settings during export."""
    if key == "rag_embedding_resolution":
        if not isinstance(value, dict):
            return value
        res_model = value.get("model")
        res_repo = value.get("gguf_repo")
        if (
            isinstance(res_model, str)
            and _is_local_path_reference(res_model, studio_home = studio_home)
        ) or (
            isinstance(res_repo, str)
            and _is_local_path_reference(res_repo, studio_home = studio_home)
        ):
            warnings.append(
                "Omitted 'rag_embedding_resolution' from portable export: references a local filesystem path."
            )
            return _OMIT_SETTING
        cleaned_res: dict[str, Any] = {}
        if res_model is not None:
            cleaned_res["model"] = res_model
        if res_repo is not None:
            cleaned_res["gguf_repo"] = res_repo
        res_backend = value.get("backend")
        if res_backend is not None:
            cleaned_res["backend"] = res_backend
        res_files = value.get("gguf_files")
        if isinstance(res_files, list):
            safe_files = [f for f in res_files if _is_safe_repo_relative_path(f)]
            if safe_files:
                cleaned_res["gguf_files"] = safe_files
        if value.get("download_pending") is True:
            warnings.append(
                "Stripped transient 'download_pending' flag from 'rag_embedding_resolution' during portable export."
            )
        if not (cleaned_res.get("gguf_repo") or cleaned_res.get("backend")):
            return _OMIT_SETTING
        return cleaned_res
    if key == "client_preferences" and isinstance(value, dict):
        translate = value.get("translate")
        if isinstance(translate, dict):
            custom_model = translate.get("customModel")
            custom_id = custom_model.get("id") if isinstance(custom_model, dict) else None
            if isinstance(custom_id, str) and (
                _is_local_path_reference(custom_id, studio_home = studio_home)
                or _is_external_connection_model_ref(custom_id)
                or _is_connection_model_ref(custom_id)
            ):
                cleaned_prefs = dict(value)
                if translate.get("modelId") == "custom":
                    cleaned_prefs.pop("translate", None)
                    warnings.append(
                        "Omitted local/non-portable 'client_preferences.translate' custom model during portable export."
                    )
                else:
                    cleaned_translate = dict(translate)
                    cleaned_translate["customModel"] = None
                    cleaned_prefs["translate"] = cleaned_translate
                    warnings.append(
                        "Omitted local/non-portable 'client_preferences.translate.customModel' during portable export."
                    )
                if not cleaned_prefs:
                    return _OMIT_SETTING
                return cleaned_prefs
        return value
    if key == "systemone_connection_modalities" and isinstance(value, dict):
        if _is_connection_model_ref(value.get("name")):
            warnings.append(
                f"Omitted '{key}' from portable export because it depends on a saved provider connection not included in settings exports."
            )
            return _OMIT_SETTING
        return value
    if key in _PORTABLE_MODEL_REF_KEYS:
        if key == "systemone_model" and isinstance(value, str):
            if value.startswith(_SYSTEMONE_FINE_TUNE_PREFIXES):
                warnings.append(
                    f"Omitted '{key}' from portable export: local fine-tune output {value!r} is host-local."
                )
                return _OMIT_SETTING
            if _is_connection_model_ref(value):
                warnings.append(
                    f"Omitted '{key}' from portable export because it depends on a saved provider connection not included in settings exports."
                )
                return _OMIT_SETTING
            if value not in _SYSTEMONE_CATALOG_MODELS:
                warnings.append(
                    f"Omitted '{key}' from portable export: unsupported SystemOne model {value!r}."
                )
                return _OMIT_SETTING
            return value
        if isinstance(value, str) and _is_local_path_reference(value, studio_home = studio_home):
            warnings.append(
                f"Omitted '{key}' from portable export: value references a local filesystem path."
            )
            return _OMIT_SETTING
        if _is_external_connection_model_ref(value):
            warnings.append(
                f"Omitted '{key}' from portable export because it depends on a saved provider connection not included in settings exports."
            )
            return _OMIT_SETTING
        return value
    if key == "model_picker_pinned_connected" and isinstance(value, list):
        kept = [item for item in value if not _is_external_connection_model_ref(item)]
        dropped = len(value) - len(kept)
        if dropped:
            warnings.append(
                f"Omitted {dropped} saved-connection entry(ies) from '{key}' during portable export."
            )
            if not kept:
                return _OMIT_SETTING
        return kept
    if key in _PORTABLE_PIN_LIST_KEYS and isinstance(value, list):
        kept = [
            item
            for item in value
            if not (
                isinstance(item, str)
                and (
                    _is_local_path_reference(item, studio_home = studio_home)
                    or _is_external_connection_model_ref(item)
                    or (key == "rag_embedding_pinned" and _is_connection_model_ref(item))
                )
            )
        ]
        dropped = len(value) - len(kept)
        if dropped:
            warnings.append(
                f"Omitted {dropped} non-portable entry(ies) from '{key}' during portable export."
            )
        return kept
    if key == "openai_api_model_aliases" and isinstance(value, list):
        kept = [
            entry
            for entry in value
            if not (
                isinstance(entry, dict)
                and isinstance(entry.get("model"), str)
                and (
                    _is_local_path_reference(entry["model"], studio_home = studio_home)
                    or _is_external_connection_model_ref(entry["model"])
                    or _is_connection_model_ref(entry["model"])
                )
            )
        ]
        dropped = len(value) - len(kept)
        if dropped:
            warnings.append(
                f"Omitted {dropped} non-portable model alias(es) from '{key}' during portable export."
            )
        return kept
    if key in _PORTABLE_MODEL_MAP_KEYS and isinstance(value, dict):
        kept_map: dict[str, Any] = {}
        dropped = 0
        for k, v in value.items():
            if isinstance(k, str) and (
                _is_local_path_reference(k, studio_home = studio_home)
                or _is_external_connection_model_ref(k)
                or _is_connection_model_ref(k)
            ):
                dropped += 1
                continue
            if key == "openai_api_auto_switch_overrides" and isinstance(v, dict):
                cleaned_override = dict(v)
                had_fields = bool(cleaned_override)
                stripped_gpu = sorted(
                    gk for gk in _OVERRIDE_HOST_LOCAL_GPU_KEYS if gk in cleaned_override
                )
                for gk in stripped_gpu:
                    cleaned_override.pop(gk, None)
                if stripped_gpu:
                    warnings.append(
                        f"Omitted machine-specific GPU selector field(s) ({', '.join(stripped_gpu)}) "
                        f"from '{key}.{k}' during portable export."
                    )
                draft_model = cleaned_override.get("spec_draft_model")
                if isinstance(draft_model, str) and (
                    _is_local_path_reference(draft_model, studio_home = studio_home)
                    or not _is_valid_hub_repo_id(draft_model)
                ):
                    cleaned_override.pop("spec_draft_model", None)
                    warnings.append(
                        f"Omitted local-path 'spec_draft_model' from '{key}.{k}' during portable export."
                    )
                extra_args = cleaned_override.get("llama_extra_args")
                if isinstance(extra_args, list) and _llama_extra_args_has_host_local_entry(
                    extra_args, studio_home = studio_home
                ):
                    cleaned_override.pop("llama_extra_args", None)
                    warnings.append(
                        f"Omitted host-local 'llama_extra_args' from '{key}.{k}' during portable export."
                    )
                if had_fields and not cleaned_override:
                    continue
                kept_map[k] = cleaned_override
            else:
                kept_map[k] = v
        if dropped:
            warnings.append(
                f"Omitted {dropped} local-path model entry(ies) from '{key}' during portable export."
            )
        return kept_map
    return value


def build_export_result(
    raw_settings: Mapping[str, Any],
    *,
    portable_only: bool = False,
    exported_at: Optional[str] = None,
    read_warnings: Optional[list[str]] = None,
    studio_home: Optional[Path] = None,
) -> ExportResult:
    """Classify and sanitize raw `app_settings` rows into an export document."""
    portable: dict[str, Any] = {}
    machine_specific: dict[str, Any] = {}
    excluded_keys: list[str] = []
    unknown_keys: list[str] = []
    scrubbed_keys: list[str] = []
    warnings: list[str] = list(read_warnings or [])

    rag_model_raw = raw_settings.get("rag_embedding_model")
    rag_model_is_local = isinstance(rag_model_raw, str) and _is_local_path_reference(
        rag_model_raw, studio_home = studio_home
    )
    rag_backend_raw = raw_settings.get("rag_embedding_backend")
    rag_res_raw = raw_settings.get("rag_embedding_resolution")
    rag_is_connection = (
        _is_connection_model_ref(rag_model_raw)
        or (isinstance(rag_backend_raw, str) and rag_backend_raw.strip().lower() == "connection")
        or (
            isinstance(rag_res_raw, dict)
            and (
                _is_connection_model_ref(rag_res_raw.get("model"))
                or (
                    isinstance(rag_res_raw.get("backend"), str)
                    and rag_res_raw["backend"].strip().lower() == "connection"
                )
            )
        )
    )
    hub_endpoint_raw = raw_settings.get("hub_hf_endpoint")
    hub_endpoint_is_loopback = False
    if isinstance(hub_endpoint_raw, str) and hub_endpoint_raw.strip():
        try:
            _validate_hub_endpoint(hub_endpoint_raw, allow_loopback = True)
        except SettingsTransferError:
            pass
        else:
            candidate = (
                hub_endpoint_raw.rstrip("/")
                if "://" in hub_endpoint_raw
                else f"https://{hub_endpoint_raw.rstrip('/')}"
            )
            hub_endpoint_is_loopback = _is_loopback_host(urlsplit(candidate).hostname)

    for key in sorted(raw_settings):
        value = raw_settings[key]
        if is_excluded_key(key):
            excluded_keys.append(key)
            continue
        if key in PORTABLE_SETTING_KEYS:
            if rag_is_connection and key in {
                "rag_embedding_model",
                "rag_embedding_gguf_repo",
                "rag_embedding_backend",
                "rag_embedding_resolution",
            }:
                warnings.append(
                    f"Omitted '{key}' from portable export because it depends on a saved provider connection not included in settings exports."
                )
                continue
            if rag_model_is_local and key in {
                "rag_embedding_gguf_repo",
                "rag_embedding_backend",
                "rag_embedding_resolution",
            }:
                warnings.append(
                    f"Omitted '{key}' from portable export because 'rag_embedding_model' references a local path."
                )
                continue
            if hub_endpoint_is_loopback and key == "hub_datasets_server_follows_endpoint":
                warnings.append(
                    f"Omitted '{key}' from portable export because 'hub_hf_endpoint' points to a host-local loopback mirror."
                )
                continue
            secret_reason = _find_secret_reason(value, path = key)
            if secret_reason is not None:
                scrubbed_keys.append(key)
                warnings.append(f"Excluded '{key}' from export: detected {secret_reason}.")
                continue
            if key == "hub_hf_endpoint":
                try:
                    _validate_hub_endpoint(value, key = key, allow_loopback = False)
                except SettingsTransferError as exc:
                    scrubbed_keys.append(key)
                    warnings.append(f"Excluded '{key}' from export: {exc}")
                    continue
            sanitized = _sanitize_portable_for_export(key, value, warnings, studio_home = studio_home)
            if sanitized is _OMIT_SETTING:
                continue
            portable[key] = sanitized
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

    if unknown_keys:
        warnings.append(
            f"Omitted {len(unknown_keys)} unclassified setting(s) not in the export allowlist."
        )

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


def parse_settings_document(
    raw_text: str,
    *,
    source_name: str = "<input>",
    studio_home: Optional[Path] = None,
) -> dict[str, Any]:
    """Parse and strictly validate a YAML or JSON settings document."""
    if not raw_text.strip():
        raise SettingsTransferError(f"Settings file '{source_name}' is empty.")

    stripped = raw_text.lstrip()
    parsed: Any
    if stripped.startswith("{"):
        try:
            parsed = json.loads(raw_text)
        except (json.JSONDecodeError, ValueError, RecursionError) as json_exc:
            import yaml
            try:
                parsed = yaml.safe_load(raw_text)
            except (yaml.YAMLError, ValueError, RecursionError) as yaml_exc:
                raise SettingsTransferError(
                    f"Failed to parse JSON/YAML from '{source_name}': {json_exc}; {yaml_exc}"
                ) from yaml_exc
    else:
        import yaml
        try:
            parsed = yaml.safe_load(raw_text)
        except (yaml.YAMLError, ValueError, RecursionError) as exc:
            raise SettingsTransferError(
                f"Failed to parse YAML from '{source_name}': {exc}"
            ) from exc

    if not isinstance(parsed, Mapping):
        raise SettingsTransferError(
            f"Settings document '{source_name}' must be a mapping at top level."
        )

    allowed_top_keys = {"schema_version", "exported_at", "portable", "machine_specific"}
    unexpected_top = sorted(
        _escape_terminal_text(str(k)) for k in parsed if k not in allowed_top_keys
    )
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

    token = _VALIDATION_STUDIO_HOME.set(studio_home)
    try:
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
    finally:
        _VALIDATION_STUDIO_HOME.reset(token)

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
    node_budget = [_MAX_JSON_NODES]
    for raw_key, raw_value in raw_section.items():
        if not isinstance(raw_key, str):
            raise SettingsTransferError(
                f"Section '{section_name}' contains non-string setting key {raw_key!r}."
            )
        key = raw_key
        safe_key = _escape_terminal_text(key)
        if _looks_like_secret_value(key):
            raise SettingsTransferError(
                f"Refusing to import setting with secret/token-like key in '{section_name}'."
            )
        if is_excluded_key(key):
            raise SettingsTransferError(
                f"Refusing to import excluded or secret setting '{safe_key}' in '{section_name}'."
            )
        if key in other_section_keys:
            raise SettingsTransferError(
                f"Setting '{safe_key}' belongs in '{other_section_name}', not '{section_name}'."
            )
        if key not in allowed_keys:
            raise SettingsTransferError(f"Unknown setting '{safe_key}' in '{section_name}'.")
        clean_value = _validate_json_compatible(
            raw_value,
            path = f"{section_name}.{key}",
            _seen = {id(raw_section)},
            _budget = node_budget,
        )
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
        _validate_host_machine_paths(machine_specific)
        for key in sorted(machine_specific):
            target_entries[key] = ("machine_specific", machine_specific[key])
    else:
        overrides = portable.get("openai_api_auto_switch_overrides")
        if isinstance(overrides, Mapping):
            for model_key, override in overrides.items():
                if not isinstance(override, Mapping):
                    continue
                present_gpu = sorted(gk for gk in _OVERRIDE_HOST_LOCAL_GPU_KEYS if gk in override)
                if present_gpu:
                    raise SettingsTransferError(
                        f"Setting 'openai_api_auto_switch_overrides.{model_key}' contains machine-specific "
                        f"GPU selector field(s) ({', '.join(present_gpu)}); re-run with --include-machine "
                        "to apply device-bound GPU selectors."
                    )
                extra_args = override.get("llama_extra_args")
                if isinstance(extra_args, list):
                    device_flags = sorted(
                        {
                            flag
                            for arg in extra_args
                            if isinstance(arg, str)
                            and (flag := _normalize_llama_flag_name(arg))
                            in _LLAMA_HOST_LOCAL_DEVICE_FLAGS
                        }
                    )
                    if device_flags:
                        raise SettingsTransferError(
                            f"Setting 'openai_api_auto_switch_overrides.{model_key}.llama_extra_args' "
                            f"contains machine-specific GPU/device flag(s) ({', '.join(device_flags)}); "
                            "re-run with --include-machine to apply device-bound flags."
                        )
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

    managed_keys = (
        PORTABLE_SETTING_KEYS | MACHINE_SPECIFIC_SETTING_KEYS
        if include_machine
        else PORTABLE_SETTING_KEYS
    )

    if replace:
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
    else:
        has_legacy_rag_import = any(
            k in target_entries
            for k in ("rag_embedding_model", "rag_embedding_gguf_repo", "rag_embedding_backend")
        )
        if (
            has_legacy_rag_import
            and "rag_embedding_resolution" not in target_entries
            and current_settings.get("rag_embedding_resolution") is not None
        ):
            # `_get_stored_state()` prefers a dict `rag_embedding_resolution` over legacy keys, so a
            # merge importing legacy RAG settings without a resolution row must clear any stale one.
            changes.append(
                SettingChange(
                    key = "rag_embedding_resolution",
                    section = "portable",
                    action = "remove",
                    old_value = current_settings["rag_embedding_resolution"],
                )
            )
        rag_model_changed = "rag_embedding_model" in target_entries and not _values_equal(
            current_settings.get("rag_embedding_model"), target_entries["rag_embedding_model"][1]
        )
        if rag_model_changed or "rag_embedding_resolution" in target_entries:
            # Clear stale pre-resolution legacy companion rows when switching the RAG embedding model
            # or importing a new resolution without carrying those companion keys.
            for companion_key in ("rag_embedding_gguf_repo", "rag_embedding_backend"):
                if (
                    companion_key not in target_entries
                    and current_settings.get(companion_key) is not None
                ):
                    changes.append(
                        SettingChange(
                            key = companion_key,
                            section = "portable",
                            action = "remove",
                            old_value = current_settings[companion_key],
                        )
                    )

    expected_managed_snapshot = {
        key: current_settings[key] for key in sorted(current_settings) if key in managed_keys
    }

    return ImportPlan(
        changes = changes,
        unchanged_keys = unchanged_keys,
        skipped_machine_keys = skipped_machine_keys,
        include_machine = include_machine,
        replace = replace,
        db_exists = db_exists,
        db_path = studio_settings_db_path(studio_home),
        expected_managed_snapshot = expected_managed_snapshot,
    )


def _contains_secret_or_credentials(key: str, value: Any) -> bool:
    if _find_secret_reason(value, path = key) is not None:
        return True
    if key == "hub_hf_endpoint" and isinstance(value, str) and value.strip():
        candidate = value.strip()
        if "://" not in candidate:
            candidate = f"https://{candidate}"
        if _url_has_credentials(candidate):
            return True
    return False


def _format_value_preview(
    value: Any,
    *,
    key: str = "",
    max_len: int = 120,
) -> str:
    if _contains_secret_or_credentials(key, value):
        return "<redacted>"
    rendered = _escape_terminal_text(json.dumps(value, sort_keys = True, ensure_ascii = False))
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
                    f"  + [{change.section}] {change.key}: "
                    f"{_format_value_preview(change.new_value, key = change.key)}"
                )
            elif change.action == "change":
                lines.append(
                    f"  ~ [{change.section}] {change.key}: "
                    f"{_format_value_preview(change.old_value, key = change.key)} -> "
                    f"{_format_value_preview(change.new_value, key = change.key)}"
                )
            elif change.action == "remove":
                lines.append(
                    f"  - [{change.section}] {change.key}: "
                    f"{_format_value_preview(change.old_value, key = change.key)}"
                )

    if plan.skipped_machine_keys:
        lines.append(
            f"Skipped machine-specific settings ({len(plan.skipped_machine_keys)}): "
            + ", ".join(plan.skipped_machine_keys)
        )
        lines.append("Re-run with --include-machine to also import machine-specific settings.")

    if plan.restart_required_keys:
        lines.append(
            "Note: Restart Unsloth Studio (if currently running) so changes to "
            + ", ".join(plan.restart_required_keys)
            + " take effect in the live server process."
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

    managed_keys = (
        PORTABLE_SETTING_KEYS | MACHINE_SPECIFIC_SETTING_KEYS
        if plan.include_machine
        else PORTABLE_SETTING_KEYS
    )

    conn = sqlite3.connect(str(db_path), timeout = 5.0, isolation_level = None)
    try:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA busy_timeout = 5000")
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(_APP_SETTINGS_TABLE_DDL)

        live_rows = conn.execute("SELECT key, value_json FROM app_settings ORDER BY key").fetchall()
        live_managed: dict[str, Any] = {}
        for row_key, raw_json in live_rows:
            if row_key not in managed_keys:
                continue
            try:
                live_managed[row_key] = json.loads(raw_json)
            except (TypeError, ValueError) as exc:
                raise SettingsTransferError(
                    f"Existing setting '{row_key}' became unreadable before apply; aborting."
                ) from exc

        if not _values_equal(live_managed, plan.expected_managed_snapshot):
            raise SettingsTransferError(
                "Studio settings changed concurrently since the diff preview; "
                "aborting without applying stale changes. Re-run the import to review the updated diff."
            )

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


def _assert_not_studio_db_path(output: Path, studio_home: Path) -> None:
    db_path = studio_settings_db_path(studio_home)
    protected = (
        db_path,
        Path(f"{db_path}-wal"),
        Path(f"{db_path}-shm"),
    )
    resolved_output = output.expanduser().resolve()
    for target in protected:
        resolved_target = target.expanduser().resolve()
        if resolved_output == resolved_target:
            raise SettingsTransferError(f"Refusing to overwrite Studio database file: {output}")
        try:
            if target.exists() and output.exists() and os.path.samefile(output, target):
                raise SettingsTransferError(f"Refusing to overwrite Studio database file: {output}")
        except OSError:
            pass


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
        if not output_to_stdout:
            assert output is not None
            _assert_not_studio_db_path(output, resolved_home)
        chosen_fmt = _infer_export_format(None if output_to_stdout else output, fmt)
        raw_settings, read_warnings, _db_exists = read_studio_settings(resolved_home)
        result = build_export_result(
            raw_settings,
            portable_only = portable_only,
            read_warnings = read_warnings,
            studio_home = resolved_home,
        )
        serialized = serialize_settings_document(result.document, fmt = chosen_fmt)
    except (SettingsTransferError, OSError, sqlite3.Error) as exc:
        typer.echo(f"Error: {_escape_terminal_text(str(exc))}", err = True)
        raise typer.Exit(code = 1) from exc

    for warning in result.warnings:
        typer.echo(f"Warning: {_escape_terminal_text(warning)}", err = True)

    if output_to_stdout:
        typer.echo(serialized, nl = False)
        return

    assert output is not None
    try:
        _atomic_write_text(output, serialized)
    except OSError as exc:
        typer.echo(
            f"Error writing '{_escape_terminal_text(str(output))}': {_escape_terminal_text(str(exc))}",
            err = True,
        )
        raise typer.Exit(code = 1) from exc

    summary = (
        f"Exported {result.portable_count} portable"
        + ("" if portable_only else f" and {result.machine_count} machine-specific")
        + f" setting(s) to {output}"
    )
    notes: list[str] = []
    if result.excluded_keys:
        notes.append(f"excluded {len(result.excluded_keys)} secret/ephemeral key(s)")
    if result.unknown_keys:
        notes.append(f"omitted {len(result.unknown_keys)} unclassified key(s)")
    if notes:
        summary += f" ({'; '.join(notes)})"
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
            source_name = "<stdin>"
            try:
                raw_text = sys.stdin.read()
            except UnicodeDecodeError as exc:
                raise SettingsTransferError(
                    f"Settings input '{source_name}' is not valid UTF-8: {exc}"
                ) from exc
        else:
            try:
                st = os.stat(file)
            except FileNotFoundError as exc:
                raise SettingsTransferError(f"Settings file not found: {file}") from exc
            if not stat.S_ISREG(st.st_mode):
                raise SettingsTransferError(f"Settings path is not a regular file: {file}")
            source_name = str(file)
            try:
                raw_text = file.read_text(encoding = "utf-8")
            except UnicodeDecodeError as exc:
                raise SettingsTransferError(
                    f"Settings file '{file}' is not valid UTF-8: {exc}"
                ) from exc

        resolved_home = resolve_studio_home(studio_home)
        document = parse_settings_document(
            raw_text, source_name = source_name, studio_home = resolved_home
        )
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
        typer.echo(f"Error: {_escape_terminal_text(str(exc))}", err = True)
        raise typer.Exit(code = 1) from exc

    for warning in read_warnings:
        typer.echo(f"Warning: {_escape_terminal_text(warning)}", err = True)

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
    except (SettingsTransferError, OSError, sqlite3.Error) as exc:
        typer.echo(f"Error applying settings: {_escape_terminal_text(str(exc))}", err = True)
        raise typer.Exit(code = 1) from exc

    typer.echo(
        f"Applied {counts['added']} added, {counts['changed']} changed, "
        f"{counts['removed']} removed setting(s)."
    )
    if plan.restart_required_keys:
        typer.echo(
            "Restart Unsloth Studio (if currently running) to reload: "
            + ", ".join(plan.restart_required_keys)
            + "."
        )
