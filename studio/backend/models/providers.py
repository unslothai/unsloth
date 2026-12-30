# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Pydantic schemas for the external LLM providers API."""

from __future__ import annotations

import re
from typing import Annotated, Literal, Optional
from urllib.parse import quote

from pydantic import (
    ConfigDict,
    Field,
    StrictBool,
    StringConstraints,
    ValidationError,
    field_validator,
    model_serializer,
)

from utils.first_token_timeout import MAX_MINUTES as FIRST_TOKEN_MAX_MINUTES
from utils.lazy_model import BaseModel

ProviderApiType = Literal["chat_completions", "responses", "systemone"]
ProviderCompactionMode = Literal["summary", "provider", "rolling", "checkpoint"]

ReasoningLevel = Literal["minimal", "low", "medium", "high", "xhigh", "max"]
# One line of printable text with no space at either end.
ReasoningLevelValue = Annotated[
    str,
    StringConstraints(
        max_length = 64,
        pattern = r"^[^\s\x00-\x1f\x7f]([^\x00-\x1f\x7f]*[^\s\x00-\x1f\x7f])?$",
    ),
]


class ProviderReasoningConfig(BaseModel):
    """Explicit Custom Chat Completions wire dialect, never inferred from the URL."""

    model_config = ConfigDict(extra = "forbid")

    enabled: StrictBool
    style: Literal[
        "reasoning_effort", "reasoning", "thinking", "chat_template_kwargs.enable_thinking"
    ]
    # Level to the value sent for it, on the two styles that send one; unset keeps the server's list.
    effort_levels: Optional[dict[ReasoningLevel, ReasoningLevelValue]] = Field(None, min_length = 1)

    @model_serializer(mode = "wrap")
    def _omit_unset_levels(self, handler):
        # Clients from before effort_levels reject a config with a key they do not know.
        data = handler(self)
        if data.get("effort_levels") is None:
            data.pop("effort_levels", None)
        return data


def normalize_provider_reasoning_config(value) -> Optional[dict]:
    """Treat absent or corrupt persisted/internal configuration as unconfigured."""
    if isinstance(value, ProviderReasoningConfig):
        value = value.model_dump()
    try:
        return ProviderReasoningConfig.model_validate(value).model_dump()
    except (ValidationError, TypeError, ValueError):
        return None


def custom_effort_levels(config: Optional[dict]) -> dict[str, str]:
    """The levels set on a Custom connection, each with the value to send; empty when not in use."""
    if (
        not config
        or not config["enabled"]
        or config["style"] not in ("reasoning_effort", "reasoning")
    ):
        return {}
    return config.get("effort_levels") or {}


def validate_provider_reasoning_contract(provider_type: str, api_type: str, config) -> None:
    if config is None:
        return
    if provider_type != "custom":
        raise ValueError("reasoning_config is supported only for Custom connections.")
    normalized = normalize_provider_reasoning_config(config)
    if normalized and normalized["enabled"] and api_type != "chat_completions":
        raise ValueError("Enabled Custom reasoning requires the Chat Completions API.")


MAX_JSON_SAFE_INTEGER = 9_007_199_254_740_991
_MAX_EXTRA_HEADERS = 16
_MAX_HEADER_NAME = 64
_MAX_HEADER_VALUE = 1024
_HEADER_NAME_RE = re.compile(r"^[!#$%&'*+\-.^_`|~0-9A-Za-z]+$")
# httpx encodes header values as ASCII; anything else fails every request to the connection.
_HEADER_VALUE_RE = re.compile(r"^[\t\x20-\x7e]*$")
_HEADER_SAFE_CHARS = "".join(chr(c) for c in range(0x20, 0x7F) if chr(c) != "%")
_HEADER_TEMPLATE_RE = re.compile(r"\{\{\s*([A-Z][A-Z0-9_]*)\s*\}\}")
_FORBIDDEN_EXTRA_HEADERS = frozenset(
    {
        "authorization",
        "proxy-authorization",
        "cookie",
        "set-cookie",
        "host",
        "content-length",
        "content-type",
        "connection",
        "transfer-encoding",
        "te",
        "trailer",
        "upgrade",
        "keep-alive",
        "api-key",
        "x-api-key",
        "x-goog-api-key",
    }
)


def normalize_provider_extra_headers(value) -> dict[str, str]:
    """Validate a connection's extra headers. Empty or absent becomes {}."""
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError("extra_headers must be an object of header name to value.")
    if len(value) > _MAX_EXTRA_HEADERS:
        raise ValueError(f"At most {_MAX_EXTRA_HEADERS} extra headers are allowed.")
    headers: dict[str, str] = {}
    for raw_name, raw_value in value.items():
        if not isinstance(raw_name, str) or not isinstance(raw_value, str):
            raise ValueError("extra_headers keys and values must be strings.")
        name = raw_name.strip()
        if not name or len(name) > _MAX_HEADER_NAME or not _HEADER_NAME_RE.fullmatch(name):
            raise ValueError(f"Invalid extra header name: {raw_name!r}.")
        if name.lower() in _FORBIDDEN_EXTRA_HEADERS:
            raise ValueError(f"Cannot set reserved header {name!r}.")
        if not _HEADER_VALUE_RE.fullmatch(raw_value):
            raise ValueError(f"Header {name!r} must be printable ASCII on one line.")
        if len(raw_value) > _MAX_HEADER_VALUE:
            raise ValueError(f"Header {name!r} is too long.")
        # h11 refuses a value with surrounding whitespace.
        headers[name] = raw_value.strip(" \t")
    return headers


AUTO_COMPACT_TOKENS_MIN = 1_000
AUTO_COMPACT_TOKENS_MAX = 1_200_000
AUTO_COMPACT_PERCENT_MIN = 10
AUTO_COMPACT_PERCENT_MAX = 100
_MAX_AUTO_COMPACT_MODELS = 500


def normalize_auto_compact_percent_by_model(value) -> dict[str, int]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError("auto_compact_percent_by_model must be an object of model ID to percent.")
    if len(value) > _MAX_AUTO_COMPACT_MODELS:
        raise ValueError(f"At most {_MAX_AUTO_COMPACT_MODELS} per-model limits are allowed.")
    limits: dict[str, int] = {}
    for raw_model, percent in value.items():
        model = raw_model.strip() if isinstance(raw_model, str) else ""
        if not model or len(model) > 512:
            raise ValueError(f"Invalid model ID: {raw_model!r}.")
        if (
            not isinstance(percent, int)
            or isinstance(percent, bool)
            or not AUTO_COMPACT_PERCENT_MIN <= percent <= AUTO_COMPACT_PERCENT_MAX
        ):
            raise ValueError(
                f"The auto-compact percent for {model!r} must be a whole number between "
                f"{AUTO_COMPACT_PERCENT_MIN} and {AUTO_COMPACT_PERCENT_MAX}."
            )
        limits[model] = percent
    return limits


class AutoCompactPercentMixin(BaseModel):
    auto_compact_percent: Optional[int] = Field(
        None,
        strict = True,
        ge = AUTO_COMPACT_PERCENT_MIN,
        le = AUTO_COMPACT_PERCENT_MAX,
        description = (
            "Optional share of the model's context window, in percent, after which chats on "
            "this connection compact; replaces auto_compact_tokens and the 75% default"
        ),
    )
    auto_compact_percent_by_model: Optional[dict[str, int]] = Field(
        default = None,
        description = (
            "Optional per-model auto_compact_percent, keyed by model ID; a model without one "
            "uses the connection's"
        ),
    )

    @field_validator("auto_compact_percent_by_model", mode = "before")
    @classmethod
    def _validate_auto_compact_percent_by_model(cls, value):
        if value is None:
            return None
        return normalize_auto_compact_percent_by_model(value)


def render_provider_extra_headers(
    headers: dict[str, str] | None, variables: dict[str, str] | None = None
) -> dict[str, str]:
    """Replace ``{{ VAR }}`` placeholders. Unknown names become empty strings."""
    if not headers:
        return {}
    values = variables or {}

    def replace(match: re.Match[str]) -> str:
        # Substituted ids and model names are arbitrary text; percent-encode what httpx cannot send.
        return quote(values.get(match.group(1), ""), safe = _HEADER_SAFE_CHARS)

    return {
        name: _HEADER_TEMPLATE_RE.sub(replace, value).strip(" \t")
        for name, value in headers.items()
    }


class ProviderRegistryEntry(BaseModel):
    """A supported provider type with its default configuration."""

    provider_type: str = Field(..., description = "Provider identifier (e.g. 'openai', 'mistral')")
    display_name: str = Field(..., description = "Human-readable provider name")
    base_url: str = Field(..., description = "Default API base URL")
    default_models: list[str] = Field(
        default_factory = list, description = "Well-known model IDs for this provider"
    )

    model_capabilities: dict[str, dict[str, bool]] = Field(default_factory = dict)
    supports_streaming: bool = Field(
        True, description = "Whether this provider supports SSE streaming"
    )
    supports_vision: bool = Field(
        False, description = "Whether this provider supports vision/image input"
    )
    supports_tool_calling: bool = Field(
        False, description = "Whether this provider supports tool/function calling"
    )
    supports_studio_tools: bool = Field(
        False,
        description = "Whether Unsloth runs its own tool loop (search/code/MCP/RAG) against this provider",
    )
    hidden: bool = Field(
        False,
        description = "Backend-only entry; the UI surfaces it via a custom preset, not the dropdown",
    )

    auth_kind: Literal["api_key", "chatgpt_oauth", "github_oauth"] = "api_key"
    api_key_url: Optional[str] = Field(
        None, description = "Provider console page where an API key is created"
    )
    base_url_editable: bool = True
    model_ids_editable: bool = True
    model_list_mode: Literal["remote", "curated"] = Field(
        "remote",
        description = "remote = fetch /models; curated = huge catalogs — UI uses defaults + manual IDs only",
    )
    available_but_off: bool = Field(
        False, description = "Listed for the owner to turn on; it cannot be connected or used yet"
    )


class ExtraHeadersMixin(BaseModel):
    extra_headers: Optional[dict[str, str]] = Field(
        default = None,
        description = "Optional request headers. Values may include {{CHAT_SESSION_ID}}.",
    )

    @field_validator("extra_headers", mode = "before")
    @classmethod
    def _validate_extra_headers(cls, value):
        if value is None:
            return None
        return normalize_provider_extra_headers(value)


class FirstTokenTimeoutMixin(BaseModel):
    first_token_timeout_minutes: Optional[int] = Field(
        None,
        strict = True,
        ge = 0,
        le = FIRST_TOKEN_MAX_MINUTES,
        description = (
            "How long this connection may wait for its first token, in minutes (0 = Unlimited); "
            "null uses Settings → Chat → First-token waiting limit"
        ),
    )


class ProviderCreate(ExtraHeadersMixin, AutoCompactPercentMixin, FirstTokenTimeoutMixin):
    """Request to create a saved provider configuration."""

    api_type: ProviderApiType = "chat_completions"
    reasoning_config: Optional[ProviderReasoningConfig] = None

    provider_type: str = Field(..., description = "Provider type from the registry")
    display_name: str = Field(..., description = "User-chosen label (e.g. 'My OpenAI Key')")
    base_url: Optional[str] = Field(
        None,
        description = "Custom base URL (overrides registry default). Omit to use the default.",
    )
    models: list[str] = Field(
        default_factory = list,
        description = "Enabled model IDs for this connection",
    )
    available_models: list[str] = Field(
        default_factory = list,
        description = "Discovered catalog model IDs last fetched for this connection",
    )
    manual_models: list[str] = Field(
        default_factory = list,
        description = "Enabled model IDs the user typed by hand rather than picked from the catalog",
    )
    max_output_tokens: Optional[int] = Field(
        None,
        strict = True,
        ge = 64,
        le = MAX_JSON_SAFE_INTEGER,
        description = "Optional maximum Max Tokens cap for this connection",
    )
    auto_compact_tokens: Optional[int] = Field(
        None,
        strict = True,
        ge = 1_000,
        le = AUTO_COMPACT_TOKENS_MAX,
        description = (
            "Optional token count after which chats on this connection compact, "
            "instead of the default three quarters of the model's context window"
        ),
    )
    compaction_mode: Optional[ProviderCompactionMode] = Field(
        None,
        description = (
            "What chats on this connection do once they pass the auto-compact trigger: "
            "'summary' (the default) asks the same model to summarise the older turns; "
            "'provider' has Claude or OpenAI compact them itself, else is 'summary'; "
            "'rolling' drops just enough whole oldest turns on each request; 'checkpoint' "
            "resets to the latest turn. These two make no summary call, and dropped turns go "
            "to the thread's archive, where search_conversation finds them"
        ),
    )

    encrypted_api_key: Optional[str] = Field(
        None,
        description = "Optional RSA-encrypted API key to persist for this connection",
    )
    shared: bool = Field(
        False,
        description = "Let every account on this installation use this connection (owner only)",
    )
    request_usage: bool = Field(
        False,
        description = "Ask this Custom connection for exact streamed token usage (stream_options.include_usage)",
    )
    remote_tools_only: bool = Field(
        False,
        description = "Remote Unsloth only: never run this connection's tools on this machine; refuse the chat instead",
    )
    hold_mcp_tools: bool = Field(
        False,
        description = "Keep this connection's MCP tool list fixed and add new matches after the message",
    )


class ProviderUpdate(ExtraHeadersMixin, AutoCompactPercentMixin, FirstTokenTimeoutMixin):
    """Request to update a saved provider configuration."""

    api_type: Optional[ProviderApiType] = None
    reasoning_config: Optional[ProviderReasoningConfig] = None

    display_name: Optional[str] = Field(None, description = "New display name")
    base_url: Optional[str] = Field(None, description = "New base URL")
    is_enabled: Optional[bool] = Field(None, description = "Enable or disable this provider")
    models: Optional[list[str]] = Field(None, description = "Enabled model IDs for this connection")
    available_models: Optional[list[str]] = Field(
        None,
        description = "Discovered catalog model IDs last fetched for this connection",
    )
    manual_models: Optional[list[str]] = Field(
        None,
        description = "Enabled model IDs the user typed by hand rather than picked from the catalog",
    )
    max_output_tokens: Optional[int] = Field(
        None,
        strict = True,
        ge = 64,
        le = MAX_JSON_SAFE_INTEGER,
        description = "Optional maximum Max Tokens cap for this connection",
    )
    auto_compact_tokens: Optional[int] = Field(
        None,
        strict = True,
        ge = 1_000,
        le = AUTO_COMPACT_TOKENS_MAX,
        description = (
            "Optional token count after which chats on this connection compact, "
            "instead of the default three quarters of the model's context window"
        ),
    )
    compaction_mode: Optional[ProviderCompactionMode] = Field(
        None,
        description = (
            "What chats on this connection do once they pass the auto-compact trigger: "
            "'summary' (the default) asks the same model to summarise the older turns; "
            "'provider' has Claude or OpenAI compact them itself, else is 'summary'; "
            "'rolling' drops just enough whole oldest turns on each request; 'checkpoint' "
            "resets to the latest turn. These two make no summary call, and dropped turns go "
            "to the thread's archive, where search_conversation finds them"
        ),
    )

    encrypted_api_key: Optional[str] = Field(
        None,
        description = "Optional RSA-encrypted replacement API key; omission preserves the saved key",
    )
    clear_api_key: bool = Field(
        False,
        description = "Explicitly remove the saved API key",
    )
    shared: Optional[bool] = Field(
        None,
        description = "Let every account on this installation use this connection (owner only)",
    )
    request_usage: Optional[bool] = Field(
        None,
        description = "Ask this Custom connection for exact streamed token usage (stream_options.include_usage)",
    )
    remote_tools_only: Optional[bool] = Field(
        None,
        description = "Remote Unsloth only: never run this connection's tools on this machine; refuse the chat instead",
    )
    hold_mcp_tools: Optional[bool] = Field(
        None,
        description = "Keep this connection's MCP tool list fixed and add new matches after the message",
    )


class ProviderCredentialMigration(BaseModel):
    """One-time browser credential migration that never replaces a saved key."""

    encrypted_api_key: str = Field(
        ...,
        min_length = 1,
        description = "RSA-encrypted legacy API key to insert only when no key exists",
    )


class ProviderResponse(BaseModel):
    """A saved provider configuration (returned by list/get endpoints)."""

    api_type: ProviderApiType = "chat_completions"
    reasoning_config: Optional[ProviderReasoningConfig] = None

    id: str = Field(..., description = "Unique provider config ID")
    provider_type: str = Field(..., description = "Provider type (e.g. 'openai')")
    display_name: str = Field(..., description = "User-chosen label")
    base_url: str = Field(..., description = "API base URL")
    is_enabled: bool = Field(True, description = "Whether this provider is enabled")

    has_api_key: bool = Field(False, description = "Whether this caller has a saved API key")

    auth_kind: Literal["api_key", "chatgpt_oauth", "github_oauth"] = "api_key"
    auth_status: Literal["disconnected", "connected", "reauthorization_required"] = "disconnected"
    models: list[str] = Field(
        default_factory = list,
        description = "Enabled model IDs for this connection",
    )
    available_models: list[str] = Field(
        default_factory = list,
        description = "Discovered catalog model IDs last fetched for this connection",
    )
    manual_models: list[str] = Field(
        default_factory = list,
        description = "Enabled model IDs the user typed by hand rather than picked from the catalog",
    )
    max_output_tokens: Optional[int] = Field(
        None,
        description = "Configured maximum Max Tokens cap for this connection",
    )
    auto_compact_tokens: Optional[int] = Field(
        None,
        description = "Configured auto-compact trigger for this connection, in tokens",
    )
    first_token_timeout_minutes: Optional[int] = Field(
        None,
        description = "Configured first-token waiting limit for this connection, in minutes",
    )
    auto_compact_percent: Optional[int] = Field(
        None,
        description = "Configured auto-compact share of the model's window, in percent",
    )
    auto_compact_percent_by_model: dict[str, int] = Field(
        default_factory = dict,
        description = "Configured per-model auto-compact percent, keyed by model ID",
    )
    compaction_mode: Optional[ProviderCompactionMode] = Field(
        None,
        description = "Configured compaction mode for this connection; null is 'summary'",
    )
    extra_headers: dict[str, str] = Field(
        default_factory = dict,
        description = "Optional request headers. Values may include {{CHAT_SESSION_ID}}.",
    )
    shared: bool = Field(False, description = "Whether every account on this installation can use it")
    request_usage: bool = Field(
        False,
        description = "Ask this Custom connection for exact streamed token usage (stream_options.include_usage)",
    )
    remote_tools_only: bool = Field(
        False,
        description = "Remote Unsloth only: never run this connection's tools on this machine; refuse the chat instead",
    )
    hold_mcp_tools: bool = Field(
        False,
        description = "Keep this connection's MCP tool list fixed and add new matches after the message",
    )
    shared_by_owner: bool = Field(
        False,
        description = "The installation owner shared this connection; this account can use but not edit it",
    )
    created_at: str = Field(..., description = "ISO 8601 creation timestamp")
    updated_at: str = Field(..., description = "ISO 8601 last-update timestamp")


class ProviderModelInfo(BaseModel):
    """A model available from an external provider."""

    id: str = Field(..., description = "Model ID as expected by the provider API")
    display_name: str = Field("", description = "Human-readable model name")
    context_length: Optional[int] = Field(None, description = "Maximum context length in tokens")
    owned_by: Optional[str] = Field(None, description = "Model owner/organization")
    capabilities: Optional[list[str]] = Field(
        None,
        description = "Per-model capability names (Ollama /api/tags: thinking, tools, vision, ...)",
    )


class ProviderModelReasoningInfo(BaseModel):
    supported_efforts: Optional[list[str]] = None
    mandatory: bool = False
    default_effort: Optional[str] = None
    default_enabled: Optional[bool] = None
    preserve_thinking_default: Optional[bool] = None
    supports_preserve_thinking: Optional[bool] = Field(
        None, description = "Custom connections: whether a request can keep earlier thoughts"
    )


class ProviderSpeechModelInfo(BaseModel):
    id: str
    max_speed: float
    shutdown_date: Optional[str] = None


class ProviderVoiceInfo(BaseModel):
    id: str = Field(..., description = "What to send as `voice` in /audio/speech")
    name: str = Field(..., description = "How the connection names the voice")


class ProviderServerModel(BaseModel):
    id: str
    state: Literal["loaded", "loading", "unloading", "unloaded", "failed"]


class ProviderServerModels(BaseModel):
    server: Optional[Literal["llama_swap", "llama_server", "ollama", "lm_studio"]] = Field(
        None, description = "Null when the server has no calls to list and unload its models"
    )
    can_load: bool = False
    models: list[ProviderServerModel] = Field(default_factory = list)


class ProviderServerModelRequest(BaseModel):
    model: str = Field(..., min_length = 1, max_length = 1000)


class ProviderModelCapabilityInfo(BaseModel):
    id: str
    input_modalities: Optional[list[str]] = None
    reasoning: Optional[ProviderModelReasoningInfo] = None
    max_output_tokens: Optional[int] = None
    supported_parameters: Optional[list[str]] = None


class CustomEngineInfo(BaseModel):
    """What a Custom connection's server says about itself, to pre-fill its reasoning settings."""

    engine: Optional[str] = Field(None, description = "Null when the server was not recognised")
    style: Optional[str] = Field(None, description = "The reasoning style this engine reads")
    reasoning: bool = Field(False, description = "It says at least one of its models can think")


class ModelCatalogResponse(BaseModel):
    fetched_at: float
    providers: dict[str, dict[str, dict]]


class ProviderModelsRequest(ExtraHeadersMixin):
    """Request to list models from an external provider."""

    api_type: ProviderApiType = "chat_completions"

    provider_id: Optional[str] = Field(
        None, description = "Saved provider config whose stored key may be used"
    )

    provider_type: str = Field(..., description = "Provider type from the registry")
    encrypted_api_key: Optional[str] = Field(
        None,
        description = "RSA-encrypted, base64-encoded API key (optional for local providers)",
    )
    base_url: Optional[str] = Field(
        None, description = "Custom base URL (overrides registry default)"
    )


class ProviderTestRequest(ExtraHeadersMixin):
    """Request to test connectivity to an external provider."""

    api_type: ProviderApiType = "chat_completions"

    provider_id: Optional[str] = Field(
        None, description = "Saved provider config whose stored key may be used"
    )

    provider_type: str = Field(..., description = "Provider type from the registry")
    encrypted_api_key: Optional[str] = Field(
        None,
        description = "RSA-encrypted, base64-encoded API key (optional for local providers)",
    )
    base_url: Optional[str] = Field(
        None, description = "Custom base URL (overrides registry default)"
    )
    model_id: Optional[str] = Field(
        None, description = "Model ID for providers that need a chat probe"
    )


class ProviderTestResult(BaseModel):
    """Result of a provider connectivity test."""

    success: bool = Field(..., description = "Whether the test succeeded")
    message: str = Field(..., description = "Human-readable result message")
    models_count: Optional[int] = Field(
        None, description = "Number of models found (if test succeeded)"
    )
    error_kind: Optional[
        Literal[
            "auth",
            "billing",
            "rate_limit",
            "not_found",
            "unreachable",
            "timeout",
            "invalid_url",
            "other",
        ]
    ] = Field(None, description = "Why a failed test failed, for the UI to point at the fix")
