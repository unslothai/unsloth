# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""External LLM provider routes: types, saved configs; API keys RSA-encrypted; tests, model listing."""

import asyncio
import hashlib
import importlib.util
import inspect
import ipaddress
import json
import re
import sys
import time
import uuid
from contextlib import closing, suppress
from datetime import date, datetime, timezone
from typing import Optional, get_args
from urllib.parse import urlsplit

import httpx
import structlog
from fastapi import APIRouter, Depends, HTTPException, Query, Request

from auth.authentication import (
    authenticated_via_api_key,
    get_current_credential,
    get_current_subject,
)

from routes.provider_credentials import (
    current_credential_write,
    provider_config_guard,
    require_ui_session,
    resolve_provider_api_key_or_400,
    serialize_provider_config,
)
from core.inference.key_exchange import (
    get_public_key_fingerprint,
    get_public_key_pem,
)
from core.inference.openai_realtime_speech import (
    OPENAI_SPEECH_MODEL_MAX_SPEEDS,
    is_direct_openai_speech_provider,
    openai_speech_voices,
)
from core.inference.providers import (
    _canonical_host,
    _transport_host,
    CLAUDE_AGENT_OFF,
    answers_decisions_only,
    claude_agent_available,
    claude_agent_enabled,
    get_base_url,
    get_connectable_provider_info,
    get_provider_info,
    list_available_providers,
    provider_base_url_for_key,
    provider_default_models,
    provider_probes_with_chat,
    validate_provider_base_url,
)
from core.inference.model_prices import catalog_prices
from core.inference.pricing import pricing_snapshot
from core.inference.custom_engines import CustomEngineReader, with_unstated
from core.inference.external_provider import (
    _CATALOG_WINDOW_PROVIDERS,
    _SERVED_WINDOW_PROVIDERS,
    ExternalProviderClient,
    reported_listing_window,
)

from core.inference import openai_codex_auth, openai_codex_client
from core.inference.server_models import (
    SERVER_MODEL_PROVIDERS,
    ServerModels,
    UnknownServerModel,
)
from core.inference.claude_agent import claude_agent_status
from routes import github_copilot_auth
from core.inference.model_catalog_snapshot import MODEL_CATALOG_CONTEXTS
from core.inference.provider_model_capabilities import (
    catalog_lookup_ids,
    MODEL_CAPABILITY_PROVIDERS,
    MODELS_DEV_URL,
    models_dev_chat_models,
    provider_model_capabilities,
    trim_models_dev_catalog,
)
from models.providers import (
    CustomEngineInfo,
    ModelCatalogResponse,
    ProviderCompactionMode,
    ProviderCreate,
    ProviderCredentialMigration,
    ProviderModelsRequest,
    ProviderModelCapabilityInfo,
    ProviderModelInfo,
    ProviderResponse,
    ProviderRegistryEntry,
    ProviderServerModelRequest,
    ProviderServerModels,
    ProviderSpeechModelInfo,
    ProviderTestRequest,
    ProviderVoiceInfo,
    ProviderTestResult,
    ProviderUpdate,
    normalize_provider_extra_headers,
    validate_provider_reasoning_contract,
)
from storage import credential_secrets, providers_db
from hub.services.models import account_access
from utils.encryption_support import EncryptionUnavailable
from utils.log_redaction import redact_url_logins
from utils.origin_policy import origin_of
from utils.paths.storage_roots import cache_root
from utils.utils import safe_curated_detail, log_and_http_error

logger = structlog.get_logger(__name__)


router = APIRouter(dependencies = [Depends(get_current_subject)])

_MAX_RESPONSES_CONNECTIVITY_MODELS = 5
_PROVIDER_CONNECTIVITY_TIMEOUT_SECONDS = 15.0
_RESPONSES_PROBE_BUDGET_SECONDS = 20.0
_API_KEY_REJECTED = "The server rejected the API key."
_NO_CREDIT = "The key was accepted, but its account has no credit."
_RATE_LIMITED = "The server is rate limiting this key right now. Try again in a moment."
_TIMED_OUT = "The server took too long to answer."
# Their /models answers without auth, so only a second request can tell a bad key apart.
_KEY_CHECKED_PROVIDERS = frozenset({"openrouter", "huggingface", "vercel"})


def _redact_url_userinfo(text: str) -> str:
    return redact_url_logins(text)


def _unreachable_detail(base_url: str) -> str:
    try:
        parts = urlsplit(base_url)
        host = parts.hostname or ""
        port = parts.port or (443 if parts.scheme == "https" else 80)
    except ValueError:
        return "Couldn't reach the server. Is it running?"
    try:
        loopback = host == "localhost" or ipaddress.ip_address(host).is_loopback
    except ValueError:
        loopback = False
    shown = f"[{host}]" if ":" in host else host
    detail = f"Couldn't reach {shown}:{port}. Is the server running?"
    if loopback:
        detail += " If Studio runs in Docker, try host.docker.internal."
    return detail


def _provider_error_kind(exc: Exception, *, listing_models: bool = False) -> str:
    """Machine-readable cause, so the UI can point at the field to fix."""
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        if status in (401, 403):
            return "auth"
        if status == 402:
            return "billing"
        if status == 429:
            return "rate_limit"
        if listing_models and status in (404, 405):
            return "not_found"
    elif isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout)):
        return "unreachable"
    elif isinstance(exc, httpx.TimeoutException):
        return "timeout"
    return "other"


def _known_provider_error(
    exc: Exception,
    base_url: str,
    *,
    listing_models: bool = False,
) -> str | None:
    kind = _provider_error_kind(exc, listing_models = listing_models)
    if kind == "auth":
        return _API_KEY_REJECTED
    if kind == "billing":
        return _NO_CREDIT
    if kind == "rate_limit":
        return _RATE_LIMITED
    if kind == "not_found":
        return "No /models endpoint at this URL (check that it ends in /v1)."
    if kind == "unreachable":
        return _unreachable_detail(base_url)
    if kind == "timeout":
        return _TIMED_OUT
    return None


def _provider_error_detail(
    exc: Exception,
    base_url: str,
    *,
    listing_models: bool = False,
) -> str:
    return _known_provider_error(
        exc, base_url, listing_models = listing_models
    ) or _redact_url_userinfo(safe_curated_detail(exc))


def _log_provider_failure(event: str, exc: Exception, **fields) -> None:
    error = _redact_url_userinfo(str(exc))
    # A traceback repeats the raw message, so it is kept only when there was nothing to redact.
    logger.error(event, error = error, exc_info = error == str(exc), **fields)


_OTHER_SERVER = (
    "This address is another server. Enter the API key for it, or remove the saved key, then save."
)
_OTHER_SERVER_HEADERS = (
    "This address is another server, and this connection has saved extra headers. "
    "Reload the page, check the headers, then save."
)
_SHARED_READ_ONLY = "This connection is shared by the installation owner. Only they can change it."


def _server_of(url: str | None) -> tuple[str, str, int] | None:
    origin = origin_of(url)
    if origin is None:
        return None
    scheme, host, port = origin
    host = _transport_host(_canonical_host(host))
    with suppress(ValueError):
        host = str(ipaddress.ip_address(host))
    return scheme, host, port


def _request_extra_headers(payload, via_api_key: bool) -> dict[str, str]:
    provider_id = getattr(payload, "provider_id", None)
    # A shared connection sends the owner's key: only the owner's saved headers go with it.
    sent_headers = "extra_headers" in getattr(payload, "model_fields_set", set())
    if sent_headers and (
        not provider_id
        or payload.encrypted_api_key
        or providers_db.get_own_provider(provider_id) is not None
    ):
        return normalize_provider_extra_headers(payload.extra_headers)
    # Saved headers can carry credentials: same gate as the saved key.
    if not provider_id or payload.encrypted_api_key or via_api_key:
        return {}
    row = providers_db.get_provider(provider_id)
    # Saved headers go only to the saved endpoint, like the saved key.
    if not row or (payload.base_url or None) != (row.get("base_url") or None):
        return {}
    return normalize_provider_extra_headers(row.get("extra_headers"))


def _typed_model_ids(typed: list[str], models: list[str]) -> list[str]:
    enabled = {model.strip() for model in models}
    return [model for model in typed if model.strip() in enabled]


def _provider_response(row: dict, *, hide_headers: bool = False) -> ProviderResponse:
    if row["provider_type"] == "github_copilot":
        auth_status = github_copilot_auth.auth_status(row["id"])
        has_api_key = auth_status == "connected"
    else:
        has_api_key = credential_secrets.provider_api_key_saved(row["id"])
        auth_status = (
            openai_codex_auth.auth_status(row["id"])
            if row["provider_type"] == "openai_codex"
            else ("connected" if has_api_key else "disconnected")
        )
    return ProviderResponse(
        id = row["id"],
        provider_type = row["provider_type"],
        display_name = row["display_name"],
        base_url = row["base_url"],
        api_type = row.get("api_type", "chat_completions"),
        reasoning_config = row.get("reasoning_config"),
        # Header values can carry credentials; other accounts and API keys never read them.
        extra_headers = (
            {}
            if hide_headers or row.get("shared_by_owner")
            else normalize_provider_extra_headers(row.get("extra_headers"))
        ),
        is_enabled = bool(row["is_enabled"]),
        has_api_key = has_api_key,
        auth_kind = (get_provider_info(row["provider_type"]) or {}).get("auth_kind", "api_key"),
        auth_status = auth_status,
        models = row.get("models") or [],
        available_models = row.get("available_models") or [],
        manual_models = row.get("manual_models") or [],
        max_output_tokens = row.get("max_output_tokens"),
        auto_compact_tokens = row.get("auto_compact_tokens"),
        first_token_timeout_minutes = row.get("first_token_timeout_minutes"),
        auto_compact_percent = row.get("auto_compact_percent"),
        auto_compact_percent_by_model = row.get("auto_compact_percent_by_model") or {},
        compaction_mode = (
            row.get("compaction_mode")
            if row.get("compaction_mode") in get_args(ProviderCompactionMode)
            else None
        ),
        shared = bool(row.get("shared")),
        request_usage = bool(row.get("request_usage")),
        remote_tools_only = bool(row.get("remote_tools_only")),
        hold_mcp_tools = bool(row.get("hold_mcp_tools")),
        shared_by_owner = bool(row.get("shared_by_owner")),
        created_at = row["created_at"],
        updated_at = row["updated_at"],
    )


def _validate_share_request(
    shared: bool | None,
    provider_type: str,
    base_url: str | None = None,
) -> None:
    if not shared:
        return
    if account_access.managed_account():
        raise HTTPException(
            status_code = 403, detail = "Only the installation owner can share providers."
        )
    if provider_type in ("openai_codex", "github_copilot"):
        raise HTTPException(
            status_code = 400,
            detail = (
                "A ChatGPT subscription connection cannot be shared."
                if provider_type == "openai_codex"
                else "A Copilot subscription connection cannot be shared."
            ),
        )
    if provider_type == "claude_agent":
        raise HTTPException(status_code = 400, detail = "A Claude Agent provider cannot be shared.")
    if providers_db.base_url_carries_credential(base_url):
        # Other accounts are shown the base URL, so a credential inside it would be shared too.
        raise HTTPException(
            status_code = 400,
            detail = "Move the credential in this base URL into the API key field to share it.",
        )


def _own_provider_or_error(provider_id: str) -> dict:
    existing = providers_db.get_own_provider(provider_id)
    if existing is not None:
        return existing
    if providers_db.is_owner_shared_provider(provider_id):
        raise HTTPException(status_code = 403, detail = _SHARED_READ_ONLY)
    raise HTTPException(status_code = 404, detail = "Provider not found")


def _validate_provider_auth_contract(
    info: dict,
    *,
    encrypted_api_key: str | None,
    base_url: str | None,
    models: list[str] | None,
    updating: bool,
    clear_api_key: bool = False,
    provider_id: str | None = None,
    persisted_models: list[str] | None = None,
    validated_account: str | None = None,
) -> None:
    if info.get("auth_kind") == "github_oauth":
        if encrypted_api_key or clear_api_key:
            raise HTTPException(400, "Use GitHub sign-in to manage this subscription credential.")
        if base_url is not None and base_url.rstrip("/") != info["base_url"]:
            raise HTTPException(400, "GitHub Copilot subscription routing is fixed.")
        return
    if info.get("auth_kind") != "chatgpt_oauth":
        return
    if encrypted_api_key or clear_api_key:
        raise HTTPException(status_code = 400, detail = "ChatGPT subscriptions do not use API keys.")
    if base_url is not None and (not updating or base_url != info["base_url"]):
        raise HTTPException(status_code = 400, detail = "ChatGPT subscription routing is fixed.")
    if models is None or (not updating and not models):
        return
    # Same evidence order as the chat route, so a save cannot persist a model every send refuses.
    if provider_id and openai_codex_client.subscription_catalog_known(provider_id):
        allowed = openai_codex_client.offered_subscription_model_ids(provider_id) | {
            slug
            for slug in (persisted_models or [])
            if openai_codex_client.offered_subscription_model(provider_id, slug) is not None
        }
    else:
        allowed = set()
        proven = not provider_id or openai_codex_client.saved_models_proven_for(
            provider_id, validated_account
        )
        if (
            persisted_models
            and proven
            and not (provider_id and openai_codex_client.subscription_catalog_stale(provider_id))
        ):
            # Already accepted once, so an upstream outage must not block unrelated edits.
            allowed |= set(persisted_models)
    if not models or not set(models).issubset(allowed):
        raise HTTPException(status_code = 400, detail = "Choose only curated Codex models.")


def _validate_max_output_tokens_contract(
    provider_type: str,
    field_was_set: bool,
    value: Optional[int] = None,
) -> None:
    """Rejects a non-null override on ChatGPT subscriptions, where the output cap is fixed."""
    if field_was_set and value is not None and provider_type in ("openai_codex", "github_copilot"):
        raise HTTPException(
            status_code = 400,
            detail = (
                "ChatGPT subscriptions use a fixed Max Tokens limit."
                if provider_type == "openai_codex"
                else "Copilot subscriptions do not support a Max Tokens override."
            ),
        )


@router.get("/public-key")
async def get_public_key(current_subject: str = Depends(get_current_subject)):
    """Return the RSA public key PEM for client-side API key encryption.

    ``fingerprint`` is a short SHA256 of the PEM; a mismatch with what the
    frontend captured at encrypt time signals the keypair rotated mid-flight.
    """
    return {
        "public_key": get_public_key_pem(),
        "fingerprint": get_public_key_fingerprint(),
    }


@router.get("/registry", response_model = list[ProviderRegistryEntry])
async def list_registry(
    include_hidden: bool = False,
    include_oauth: bool = False,
    current_subject: str = Depends(get_current_subject),
):
    """List all supported provider types with their default configurations.

    ``include_hidden=true`` also returns the backend-only entries (the
    self-hosted presets), which carry the studio-tools capability the composer
    needs. It is opt-in so that a browser still running a pre-capability bundle,
    which does not know to filter on ``hidden``, keeps seeing exactly the list
    it saw before and cannot render them as duplicate dropdown options.
    OAuth rows need ``include_hidden`` or ``include_oauth``.
    """
    entries = list_available_providers(
        include_hidden = include_hidden,
        include_oauth = include_oauth,
        catalog_models = cached_catalog_models(),
    )
    if not github_copilot_auth._client_id() and not any(
        row["provider_type"] == "github_copilot" for row in providers_db.list_providers()
    ):
        entries = [e for e in entries if e["provider_type"] != "github_copilot"]
    return entries


@router.get("/pricing")
async def get_pricing_snapshot(current_subject: str = Depends(get_current_subject)):
    """Static per-MTok pricing table the frontend uses to convert upstream
    usage into per-turn USD cost. See ``core/inference/pricing.py`` for sourcing."""
    return pricing_snapshot()


def _require_claude_agent_access(via_api_key: bool) -> None:
    require_ui_session(via_api_key)
    if account_access.managed_account():
        raise HTTPException(
            status_code = 403, detail = "Claude Agent is available only to the installation owner."
        )
    if not claude_agent_enabled():
        raise HTTPException(status_code = 403, detail = CLAUDE_AGENT_OFF)


async def _claude_agent_status_with_sdk() -> dict:
    status = await claude_agent_status()
    return {
        **status,
        "sdk_missing": importlib.util.find_spec("claude_agent_sdk") is None,
        "host_os": "windows" if sys.platform == "win32" else "unix",
    }


async def _owner_claude_agent_status(via_api_key: bool) -> dict:
    _require_claude_agent_access(via_api_key)
    return await _claude_agent_status_with_sdk()


@router.get("/claude-agent/status")
async def get_claude_agent_status(
    _current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    return await _owner_claude_agent_status(via_api_key)


@router.post("/claude-agent/install-sdk")
async def install_claude_agent_sdk(
    _current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    _require_claude_agent_access(via_api_key)
    from utils import claude_agent_runtime

    try:
        await asyncio.to_thread(claude_agent_runtime.ensure_claude_agent_sdk)
    except claude_agent_runtime.ClaudeAgentSdkUnavailable as exc:
        raise HTTPException(status_code = 503, detail = str(exc)) from None
    return await _claude_agent_status_with_sdk()


# FastAPI offloads sync reads; mutations stay on-loop to preserve atomic sequences.
@router.get("/", response_model = list[ProviderResponse])
def list_provider_configs(
    _current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    """List all saved provider configurations."""
    rows = providers_db.list_providers()
    responses = [_provider_response(row, hide_headers = via_api_key) for row in rows]
    hide_claude_agent = not claude_agent_available()
    return [
        response
        for response in responses
        if not (hide_claude_agent and response.provider_type == "claude_agent")
        and not (
            response.provider_type == "github_copilot"
            and response.auth_status == "disconnected"
            and not response.models
            and not response.available_models
        )
    ]


@router.post("/", response_model = ProviderResponse, status_code = 201)
async def create_provider_config(
    payload: ProviderCreate,
    credential: tuple = Depends(get_current_credential),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    """Create a saved provider configuration and optional encrypted API key."""

    require_ui_session(via_api_key)
    if payload.provider_type == "claude_agent":
        _require_claude_agent_access(via_api_key)
        payload = payload.model_copy(
            update = {"base_url": None, "encrypted_api_key": None, "extra_headers": {}}
        )
    info = get_connectable_provider_info(payload.provider_type)
    if info is None:
        raise HTTPException(
            status_code = 400,
            detail = f"Unknown provider type: {payload.provider_type}. "
            f"Use GET /api/providers/registry to see available types.",
        )

    try:
        validate_provider_reasoning_contract(
            payload.provider_type, payload.api_type, payload.reasoning_config
        )
    except ValueError as exc:
        raise HTTPException(status_code = 400, detail = str(exc)) from None

    _validate_max_output_tokens_contract(
        payload.provider_type,
        "max_output_tokens" in payload.model_fields_set,
        payload.max_output_tokens,
    )

    _validate_provider_auth_contract(
        info,
        encrypted_api_key = payload.encrypted_api_key,
        base_url = payload.base_url,
        models = payload.models,
        updating = False,
    )

    base_url = payload.base_url or info["base_url"]
    _validate_share_request(payload.shared, payload.provider_type, base_url)
    # An empty base URL is allowed; any other is validated before a key is decrypted.
    if base_url:
        try:
            base_url = await asyncio.to_thread(validate_provider_base_url, base_url)
        except ValueError as exc:
            raise HTTPException(status_code = 400, detail = str(exc)) from None

    api_key = resolve_provider_api_key_or_400(None, payload.encrypted_api_key)
    provider_id = uuid.uuid4().hex[:16]

    if api_key:
        credential_secrets.get_or_create_credential_encryption_key()
    with current_credential_write(credential):
        providers_db.create_provider(
            id = provider_id,
            provider_type = payload.provider_type,
            display_name = payload.display_name,
            base_url = base_url,
            models = payload.models,
            available_models = payload.available_models,
            manual_models = _typed_model_ids(payload.manual_models, payload.models),
            max_output_tokens = payload.max_output_tokens,
            api_type = payload.api_type,
            reasoning_config = payload.reasoning_config,
            extra_headers = payload.extra_headers,
            shared = payload.shared,
            request_usage = payload.request_usage,
            remote_tools_only = payload.remote_tools_only,
            hold_mcp_tools = payload.hold_mcp_tools,
            auto_compact_tokens = payload.auto_compact_tokens,
            first_token_timeout_minutes = payload.first_token_timeout_minutes,
            compaction_mode = payload.compaction_mode,
            auto_compact_percent = payload.auto_compact_percent,
            auto_compact_percent_by_model = payload.auto_compact_percent_by_model,
        )
        try:
            if api_key:
                credential_secrets.save_provider_api_key(provider_id, api_key)
        except Exception:
            providers_db.delete_provider(provider_id)
            raise

    row = providers_db.get_provider(provider_id)
    return _provider_response(row)


@router.put("/{provider_id}", response_model = ProviderResponse)
@serialize_provider_config
async def update_provider_config(
    provider_id: str,
    payload: ProviderUpdate,
    credential: tuple = Depends(get_current_credential),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    """Update a saved provider configuration."""

    require_ui_session(via_api_key)
    existing = _own_provider_or_error(provider_id)
    if existing["provider_type"] == "claude_agent":
        _require_claude_agent_access(via_api_key)
        ignored = {"base_url", "encrypted_api_key", "clear_api_key", "extra_headers"}
        payload = payload.model_copy(
            update = {
                "base_url": None,
                "encrypted_api_key": None,
                "clear_api_key": False,
                "extra_headers": None,
            }
        )
        payload.model_fields_set.difference_update(ignored)
    _validate_share_request(
        payload.shared if payload.shared is not None else existing.get("shared"),
        existing["provider_type"],
        payload.base_url or existing["base_url"],
    )

    reasoning_config_requested = "reasoning_config" in payload.model_fields_set
    effective_reasoning_config = (
        payload.reasoning_config if reasoning_config_requested else existing.get("reasoning_config")
    )
    try:
        validate_provider_reasoning_contract(
            existing["provider_type"],
            payload.api_type or existing.get("api_type", "chat_completions"),
            effective_reasoning_config,
        )
    except ValueError as exc:
        raise HTTPException(status_code = 400, detail = str(exc)) from None

    existing_info = get_provider_info(existing["provider_type"]) or {}
    max_output_tokens_requested = "max_output_tokens" in payload.model_fields_set
    _validate_max_output_tokens_contract(
        existing["provider_type"],
        max_output_tokens_requested,
        payload.max_output_tokens,
    )
    persisted_models = list(existing.get("models") or [])
    # Single ownership read: a later lookup could name a different account.
    validated_account: str | None = None
    if existing_info.get("auth_kind") == "chatgpt_oauth":
        # Bundle is shared via DB but catalog is per process; another worker may have rebound it.
        current_bundle = openai_codex_auth.load_oauth_bundle(provider_id)
        validated_account = current_bundle.get("account_id") if current_bundle else None
        current_account = validated_account
        if current_account and not openai_codex_client.subscription_catalog_matches_account(
            provider_id, current_account
        ):
            openai_codex_client.forget_subscription_models(provider_id)
            openai_codex_client.mark_subscription_catalog_stale(provider_id)
        openai_codex_client.restore_subscription_catalog(provider_id, current_bundle)
    if existing_info.get("auth_kind") == "chatgpt_oauth" and payload.models:
        # Only unproven slugs hit the catalog, so saves do not wait on upstream timeouts.
        unproven = set(payload.models) - set(persisted_models)
        if unproven:
            try:
                await openai_codex_client.ensure_subscription_models(provider_id)
            except (
                openai_codex_auth.CodexAuthError,
                openai_codex_client.CodexReauthorizationError,
            ) as exc:
                raise HTTPException(status_code = 401, detail = str(exc)) from exc
    _validate_provider_auth_contract(
        existing_info,
        encrypted_api_key = payload.encrypted_api_key,
        base_url = payload.base_url,
        models = payload.models,
        updating = True,
        clear_api_key = payload.clear_api_key,
        provider_id = provider_id,
        persisted_models = persisted_models,
        validated_account = validated_account,
    )

    if payload.clear_api_key and payload.encrypted_api_key:
        raise HTTPException(
            status_code = 400,
            detail = "Cannot replace and clear an API key in the same request",
        )

    metadata_fields = {
        "display_name",
        "base_url",
        "is_enabled",
        "models",
        "available_models",
        "manual_models",
        "max_output_tokens",
        "auto_compact_tokens",
        "first_token_timeout_minutes",
        "auto_compact_percent",
        "auto_compact_percent_by_model",
        "compaction_mode",
        "api_type",
        "reasoning_config",
        "extra_headers",
        "shared",
        "request_usage",
        "remote_tools_only",
        "hold_mcp_tools",
    }
    metadata_requested = bool(payload.model_fields_set & metadata_fields)

    # Validate only a changed base URL, or unchanged legacy rows become uneditable.
    base_url = payload.base_url
    if base_url and base_url != existing["base_url"]:
        try:
            base_url = await asyncio.to_thread(validate_provider_base_url, base_url)
        except ValueError as exc:
            raise HTTPException(status_code = 400, detail = str(exc)) from None

    if base_url and _server_of(base_url) != _server_of(
        existing["base_url"] or existing_info.get("base_url")
    ):
        # Otherwise the next request sends the old server's key, or a key in the headers, to the new one.
        if (
            not payload.encrypted_api_key
            and not payload.clear_api_key
            and credential_secrets.provider_api_key_saved(provider_id)
        ):
            raise HTTPException(status_code = 400, detail = _OTHER_SERVER)
        if existing.get("extra_headers") and "extra_headers" not in payload.model_fields_set:
            raise HTTPException(status_code = 400, detail = _OTHER_SERVER_HEADERS)

    replacement_api_key = None
    if payload.encrypted_api_key:
        credential_secrets.get_or_create_credential_encryption_key()
        replacement_api_key = resolve_provider_api_key_or_400(
            provider_id, payload.encrypted_api_key
        )
        if not replacement_api_key:
            raise HTTPException(status_code = 400, detail = "API key cannot be empty")

    manual_models = None
    if payload.manual_models is not None or payload.models is not None:
        manual_models = _typed_model_ids(
            payload.manual_models
            if payload.manual_models is not None
            else existing.get("manual_models") or [],
            payload.models if payload.models is not None else existing.get("models") or [],
        )

    metadata_updates: dict = {}
    if metadata_requested:
        metadata_updates = dict(
            id = provider_id,
            display_name = payload.display_name,
            base_url = base_url,
            is_enabled = payload.is_enabled,
            models = payload.models,
            available_models = payload.available_models,
            manual_models = manual_models,
            api_type = payload.api_type,
            shared = payload.shared,
            request_usage = payload.request_usage,
            remote_tools_only = payload.remote_tools_only,
            hold_mcp_tools = payload.hold_mcp_tools,
        )
        if max_output_tokens_requested:
            metadata_updates["max_output_tokens"] = payload.max_output_tokens
        if "auto_compact_tokens" in payload.model_fields_set:
            metadata_updates["auto_compact_tokens"] = payload.auto_compact_tokens
        if "first_token_timeout_minutes" in payload.model_fields_set:
            metadata_updates["first_token_timeout_minutes"] = payload.first_token_timeout_minutes
        if "compaction_mode" in payload.model_fields_set:
            metadata_updates["compaction_mode"] = payload.compaction_mode
        if "auto_compact_percent" in payload.model_fields_set:
            metadata_updates["auto_compact_percent"] = payload.auto_compact_percent
        if "auto_compact_percent_by_model" in payload.model_fields_set:
            metadata_updates["auto_compact_percent_by_model"] = (
                payload.auto_compact_percent_by_model or {}
            )
        if reasoning_config_requested:
            metadata_updates["reasoning_config"] = (
                payload.reasoning_config.model_dump()
                if payload.reasoning_config is not None
                else None
            )
        if "extra_headers" in payload.model_fields_set:
            metadata_updates["extra_headers"] = payload.extra_headers or {}

    # The row snapshot this request found, keyed the way update_provider takes it.
    _restorable = dict(
        display_name = existing["display_name"],
        base_url = existing["base_url"],
        is_enabled = bool(existing["is_enabled"]),
        models = existing.get("models") or [],
        available_models = existing.get("available_models") or [],
        manual_models = existing.get("manual_models") or [],
        max_output_tokens = existing.get("max_output_tokens"),
        auto_compact_tokens = existing.get("auto_compact_tokens"),
        first_token_timeout_minutes = existing.get("first_token_timeout_minutes"),
        auto_compact_percent = existing.get("auto_compact_percent"),
        auto_compact_percent_by_model = existing.get("auto_compact_percent_by_model") or {},
        compaction_mode = existing.get("compaction_mode"),
        api_type = existing.get("api_type", "chat_completions"),
        reasoning_config = existing.get("reasoning_config"),
        extra_headers = existing.get("extra_headers") or {},
        shared = bool(existing.get("shared")),
        request_usage = bool(existing.get("request_usage")),
        remote_tools_only = bool(existing.get("remote_tools_only")),
        hold_mcp_tools = bool(existing.get("hold_mcp_tools")),
    )

    def _current_matches(current: dict, field: str, written) -> bool:
        """Does the row still hold what this request wrote into that column?"""
        if field in (
            "is_enabled",
            "shared",
            "request_usage",
            "remote_tools_only",
            "hold_mcp_tools",
        ):
            return bool(current.get(field)) == bool(written)
        return current.get(field) == written

    def _restore_metadata() -> None:
        """Restores only columns this request set and still holds, so a later save is not erased."""
        if not metadata_requested:
            return
        current = providers_db.get_provider(provider_id)
        if current is None:
            return
        undo = {}
        for field, written in metadata_updates.items():
            if field == "id":
                continue
            # Explicit null clears nullable overrides; elsewhere it means "not sent".
            if written is None and field not in {
                "max_output_tokens",
                "auto_compact_tokens",
                "first_token_timeout_minutes",
                "auto_compact_percent",
                "auto_compact_percent_by_model",
                "compaction_mode",
                "reasoning_config",
                "extra_headers",
            }:
                continue
            if not _current_matches(current, field, written):
                continue
            undo[field] = _restorable[field]
        if not undo:
            return
        try:
            providers_db.update_provider(id = provider_id, **undo)
        except Exception:
            logger.exception("provider.update_metadata_rollback_failed", provider_id = provider_id)

    with current_credential_write(credential):
        credential_requested = replacement_api_key is not None or payload.clear_api_key
        if metadata_requested and credential_requested:
            # Commit metadata and key together so no process routes to the new endpoint with the old key.
            with providers_db.provider_bundle_transaction() as connection:
                providers_db.update_provider(**metadata_updates, connection = connection)
                if replacement_api_key is not None:
                    credential_secrets.save_provider_api_key(
                        provider_id,
                        replacement_api_key,
                        connection = connection,
                    )
                else:
                    credential_secrets.delete_provider_api_key(
                        provider_id,
                        connection = connection,
                    )
        else:
            if metadata_requested:
                providers_db.update_provider(**metadata_updates)
            if replacement_api_key is not None:
                credential_secrets.save_provider_api_key(provider_id, replacement_api_key)
            elif payload.clear_api_key:
                credential_secrets.delete_provider_api_key(provider_id)

    if not metadata_requested and not payload.encrypted_api_key and not payload.clear_api_key:
        raise HTTPException(status_code = 400, detail = "No fields to update")

    row = providers_db.get_provider(provider_id)
    if existing_info.get("auth_kind") == "chatgpt_oauth" and payload.models is not None:
        # Recorded after the row commit and as part of the save; a failure here undoes the row too.
        if validated_account:
            try:
                await openai_codex_auth.remember_catalog_account(provider_id, validated_account)
            except Exception:
                _restore_metadata()
                raise
    return _provider_response(row)


@router.put("/{provider_id}/api-key/migrate", response_model = ProviderResponse)
@serialize_provider_config
async def migrate_provider_api_key(
    provider_id: str,
    payload: ProviderCredentialMigration,
    credential: tuple = Depends(get_current_credential),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    """Insert a browser legacy key only when this provider has no saved key."""
    require_ui_session(via_api_key)
    row = _own_provider_or_error(provider_id)
    if row["provider_type"] == "github_copilot":
        raise HTTPException(400, "Use GitHub sign-in to manage this subscription credential.")
    api_key = resolve_provider_api_key_or_400(
        None, payload.encrypted_api_key, allow_saved_key = False
    )
    if not api_key:
        raise HTTPException(status_code = 400, detail = "API key cannot be empty")
    credential_secrets.get_or_create_credential_encryption_key()
    with current_credential_write(credential):
        credential_secrets.save_provider_api_key_if_absent(provider_id, api_key)
    return _provider_response(providers_db.get_provider(provider_id))


@router.delete("/{provider_id}", status_code = 204)
@serialize_provider_config
async def delete_provider_config(
    provider_id: str,
    credential: tuple = Depends(get_current_credential),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    """Idempotently delete a saved provider and its installation credential."""
    own_provider = providers_db.get_own_provider(provider_id)
    if own_provider is None:
        if providers_db.is_owner_shared_provider(provider_id):
            raise HTTPException(status_code = 403, detail = _SHARED_READ_ONLY)
        if account_access.managed_account():
            raise HTTPException(status_code = 404, detail = "Provider config not found")
    require_ui_session(via_api_key)
    if own_provider is not None and own_provider["provider_type"] == "github_copilot":
        async with github_copilot_auth.provider_write_guard(provider_id):
            with current_credential_write(credential):
                with closing(credential_secrets.get_connection()) as conn, conn:
                    github_copilot_auth.delete_credentials(provider_id, connection = conn)
                    providers_db.delete_provider(provider_id, connection = conn)
        return

    await openai_codex_auth.cancel_provider_flows(provider_id)
    credential_secrets.get_or_create_credential_encryption_key()

    async with openai_codex_auth.provider_oauth_write_guard(provider_id):
        with current_credential_write(credential):
            existing_api_key = credential_secrets.get_provider_api_key(provider_id)
            existing_oauth = credential_secrets.get_secret(
                credential_secrets.OPENAI_CODEX_OAUTH_KIND, provider_id
            )

            existing_oauth_flow = credential_secrets.get_secret(
                credential_secrets.OPENAI_CODEX_OAUTH_FLOW_KIND, provider_id
            )
            credential_secrets.delete_provider_api_key(provider_id)
            credential_secrets.delete_secret(
                credential_secrets.OPENAI_CODEX_OAUTH_KIND, provider_id
            )
            credential_secrets.delete_secret(
                credential_secrets.OPENAI_CODEX_OAUTH_FLOW_KIND, provider_id
            )
            try:
                providers_db.delete_provider(provider_id)
            except Exception:
                try:
                    if existing_api_key:
                        credential_secrets.save_provider_api_key(provider_id, existing_api_key)
                    if existing_oauth:
                        credential_secrets.upsert_secret(
                            credential_secrets.OPENAI_CODEX_OAUTH_KIND,
                            provider_id,
                            existing_oauth,
                        )

                    if existing_oauth_flow:
                        credential_secrets.upsert_secret(
                            credential_secrets.OPENAI_CODEX_OAUTH_FLOW_KIND,
                            provider_id,
                            existing_oauth_flow,
                        )
                except Exception:
                    logger.exception(
                        "provider.delete_credential_rollback_failed", provider_id = provider_id
                    )
                raise
            # Release the per-process catalog only after the delete commits; a rollback still needs it.
            openai_codex_client.forget_subscription_models(provider_id)


def _is_shared_saved_target(payload) -> bool:
    return bool(
        payload.provider_id
        and not payload.encrypted_api_key
        and providers_db.is_owner_shared_provider(payload.provider_id)
    )


def _shared_target_models(payload) -> set[str] | None:
    if not _is_shared_saved_target(payload):
        return None
    return set((providers_db.get_provider(payload.provider_id) or {}).get("models") or [])


def _bind_saved_provider_target(payload):
    """Use the saved provider's endpoint whenever its saved credential may be used."""
    if not payload.provider_id or payload.encrypted_api_key:
        return payload
    own = providers_db.get_own_provider(payload.provider_id)
    config = own if own is not None else providers_db.get_provider(payload.provider_id)
    if config is None:
        raise HTTPException(
            status_code = 404,
            detail = f"Provider config not found: {payload.provider_id}",
        )
    if not config["is_enabled"]:
        raise HTTPException(
            status_code = 400,
            detail = f"Provider '{config['display_name']}' is disabled.",
        )
    update = {
        "provider_type": config["provider_type"],
        "api_type": config.get("api_type", "chat_completions"),
    }
    if (
        own is not None
        and config["provider_type"] == "custom"
        and "api_type" in payload.model_fields_set
    ):
        update["api_type"] = payload.api_type
    # Pin the saved endpoint so a saved or another account's key never reaches another host.
    if (
        not payload.base_url
        or own is None
        or config["provider_type"] in ("openai_codex", "github_copilot")
        or credential_secrets.provider_api_key_saved(config["id"])
    ):
        update["base_url"] = config["base_url"]
    return payload.model_copy(update = update)


def _unlisted_model_message(model_id: str, models: list) -> str | None:
    ids = [m["id"] for m in models if isinstance(m, dict) and isinstance(m.get("id"), str)]
    if not ids or model_id in ids:
        return None
    message = f"Connected, but model '{model_id}' is not listed by this server."
    near = next((i for i in ids if i.lower() == model_id.lower()), None)
    if near:
        return f"{message} Did you mean '{near}'?"
    shown = ", ".join(ids[:3]) + (", ..." if len(ids) > 3 else "")
    return f"{message} Available: {shown}"


async def _test_custom_provider_connectivity(
    client,
    model_id: str,
    api_type: str = "chat_completions",
    base_url: str = "",
) -> ProviderTestResult:
    """Try /models first: TTS-only gateways such as Kokoro lack /chat/completions."""
    model_id = (model_id or "").strip()
    models_error: Exception | None = None
    models = None
    try:
        models = await client.list_models()
    except Exception as exc:
        models_error = exc

    if models is not None and api_type != "responses":
        return ProviderTestResult(
            success = True,
            message = (model_id and _unlisted_model_message(model_id, models))
            or f"Connected successfully. Found {len(models)} model(s).",
            models_count = len(models),
        )

    responses_model_ids: list[str] = []
    if model_id and api_type == "responses":
        responses_model_ids = [model_id]
    elif api_type == "responses" and models is not None:
        for model in models:
            candidate = model.get("id") if isinstance(model, dict) else None
            candidate = candidate.strip() if isinstance(candidate, str) else ""
            if candidate and candidate not in responses_model_ids:
                responses_model_ids.append(candidate)
            if len(responses_model_ids) >= _MAX_RESPONSES_CONNECTIVITY_MODELS:
                break
        if not responses_model_ids:
            return ProviderTestResult(
                success = False,
                message = (
                    "Connection failed: /models responded, but no model ID was available "
                    "to test the Responses endpoint."
                ),
                models_count = len(models),
            )
        model_id = responses_model_ids[0]

    if not model_id:
        if models is not None:
            return ProviderTestResult(
                success = True,
                message = f"Connected successfully. Found {len(models)} model(s).",
                models_count = len(models),
            )
        # A named cause (bad key, no credit, server down) is the answer; a model ID would not change it.
        known = _known_provider_error(models_error, base_url)
        return ProviderTestResult(
            success = False,
            message = (
                f"Connection failed: {known}"
                if known
                else "Connection failed: could not reach /models and no model ID was "
                f"provided to test further. {_provider_error_detail(models_error, base_url)}"
            ),
            models_count = None,
            error_kind = _provider_error_kind(models_error),
        )

    if api_type == "responses":
        last_failure = "Responses endpoint returned no completion."
        # Several unanswered models would otherwise keep the dialog waiting for over a minute.
        deadline = asyncio.get_running_loop().time() + _RESPONSES_PROBE_BUDGET_SECONDS
        for response_model_id in responses_model_ids:
            probe_timeout = min(
                _PROVIDER_CONNECTIVITY_TIMEOUT_SECONDS,
                deadline - asyncio.get_running_loop().time(),
            )
            if probe_timeout <= 0:
                break
            try:
                received_response = False
                model_failure: str | None = None
                response_stream = client.stream_chat_completion(
                    messages = [{"role": "user", "content": "ping"}],
                    model = response_model_id,
                    temperature = None,
                    top_p = None,
                    max_tokens = 16,
                )

                async def consume_response_stream():
                    nonlocal received_response, model_failure
                    async for line in response_stream:
                        if line.startswith("data:") and line[5:].strip() != "[DONE]":
                            try:
                                event = json.loads(line[5:])
                            except json.JSONDecodeError:
                                continue
                            if not isinstance(event, dict):
                                continue
                            received_response = received_response or bool(event.get("choices"))
                            if event.get("error"):
                                err = event["error"]
                                model_failure = (
                                    err.get("message", "Responses request failed")
                                    if isinstance(err, dict)
                                    else str(err)
                                )

                try:
                    await asyncio.wait_for(consume_response_stream(), timeout = probe_timeout)
                finally:
                    await response_stream.aclose()
                if received_response and model_failure is None:
                    return ProviderTestResult(
                        success = True,
                        message = "Connected successfully. Responses endpoint responded.",
                    )
                last_failure = model_failure or "Responses endpoint returned no completion."
            except asyncio.TimeoutError:
                last_failure = f"Responses endpoint timed out after {probe_timeout:.0f} seconds."
            except Exception as exc:
                last_failure = _provider_error_detail(exc, base_url)
        return ProviderTestResult(
            success = False,
            message = f"Connection failed: {last_failure}",
        )

    try:
        await client.create_speech(
            text = ".",
            model = model_id,
            voice = "alloy",
            response_format = "wav",
        )
        return ProviderTestResult(
            success = True,
            message = "Connected successfully. Audio speech endpoint responded.",
            models_count = None,
        )
    except Exception:
        pass

    try:
        await client.chat_completion(
            messages = [{"role": "user", "content": "ping"}],
            model = model_id,
            temperature = 0.0,
            top_p = None,
            max_tokens = 1,
        )
        return ProviderTestResult(
            success = True,
            message = "Connected successfully. Chat completions endpoint responded.",
            models_count = None,
        )
    except Exception as exc:
        # The probe's own error can be a plain 404 on a server whose /models already named the real cause.
        if _provider_error_kind(exc) == "other" and models_error is not None:
            if _known_provider_error(models_error, base_url):
                exc = models_error
        return ProviderTestResult(
            success = False,
            message = f"Connection failed: {_provider_error_detail(exc, base_url)}",
            models_count = None,
            error_kind = _provider_error_kind(exc),
        )


async def _test_by_chat(client, model_id: str, base_url: str) -> ProviderTestResult:
    """For providers with no usable model list (Azure deployments, Bedrock, Vertex, Perplexity)."""
    if not model_id:
        return ProviderTestResult(
            success = False,
            message = "Connection failed: add a model ID to test with.",
            error_kind = "other",
        )
    failure: str | None = None
    kind = "other"
    answered = False
    stream = client.stream_chat_completion(
        messages = [{"role": "user", "content": "ping"}],
        model = model_id,
        temperature = None,
        top_p = None,
        max_tokens = 16,
    )

    async def consume() -> None:
        nonlocal failure, kind, answered
        async for line in stream:
            if line.startswith("data: ") and line[6:].strip() != "[DONE]":
                event = json.loads(line[6:])
                answered = answered or bool(event.get("choices"))
                if event.get("error"):
                    failure = event["error"].get("message", "The request failed.")
                    # The stream arrives under a 200; the upstream status rides in `code`.
                    status = str(event["error"].get("code"))
                    if status in ("401", "403"):
                        failure, kind = _API_KEY_REJECTED, "auth"
                    elif status == "402":
                        failure, kind = _NO_CREDIT, "billing"
                    elif status == "429":
                        failure, kind = _RATE_LIMITED, "rate_limit"
                    # The client turns transport failures into these frames instead of raising.
                    elif status == "504":
                        failure, kind = _TIMED_OUT, "timeout"
                    elif failure.startswith("Failed to connect to "):
                        failure, kind = _unreachable_detail(base_url), "unreachable"

    try:
        try:
            await asyncio.wait_for(consume(), timeout = _PROVIDER_CONNECTIVITY_TIMEOUT_SECONDS)
        finally:
            await stream.aclose()
    except asyncio.TimeoutError:
        return ProviderTestResult(
            success = False, message = f"Connection failed: {_TIMED_OUT}", error_kind = "timeout"
        )
    except Exception as exc:
        return ProviderTestResult(
            success = False,
            message = f"Connection failed: {_provider_error_detail(exc, base_url)}",
            error_kind = _provider_error_kind(exc),
        )
    if failure is None and answered:
        return ProviderTestResult(
            success = True, message = f"Connected successfully. {model_id} answered."
        )
    failure = failure or "The model returned nothing."
    return ProviderTestResult(
        success = False,
        message = f"Connection failed: {_redact_url_userinfo(failure)}",
        error_kind = kind,
    )


async def _test_decision_connectivity(client, model_id: str) -> ProviderTestResult:
    if not model_id:
        return ProviderTestResult(
            success = False, message = "Connection failed: add a model ID to test with."
        )
    try:
        result = await client.create_decision(
            model_id,
            "The ticket says the checkout page is down.",
            {"outage": {"type": "noul", "instructions": "Is something broken?"}},
        )
        answer = result["answers"]["outage"]
        speaks_system_one = answer["type"] == "noul" and isinstance(answer["noul"], (int, float))
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code not in (404, 405):
            return ProviderTestResult(
                success = False, message = f"Connection failed: {safe_curated_detail(exc)}"
            )
        speaks_system_one = False
    except httpx.HTTPError as exc:
        return ProviderTestResult(
            success = False, message = f"Connection failed: {safe_curated_detail(exc)}"
        )
    except (ValueError, TypeError, KeyError):
        speaks_system_one = False
    if not speaks_system_one:
        return ProviderTestResult(
            success = False,
            message = "Connection failed: this endpoint does not speak the System One API.",
        )
    return ProviderTestResult(
        success = True, message = "Connected successfully. It answered a decision."
    )


@router.post("/test", response_model = ProviderTestResult)
async def test_provider(
    payload: ProviderTestRequest,
    _current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    """
    Test connectivity to an external provider.

    Makes a lightweight GET /models call to verify the API key works. Custom
    endpoints try /models first, then /audio/speech or /chat/completions when a
    model ID is available. An explicit encrypted key takes precedence over the
    saved provider key.
    """

    shared = _is_shared_saved_target(payload)
    payload = _bind_saved_provider_target(payload)
    info = get_connectable_provider_info(payload.provider_type)
    if info is None:
        raise HTTPException(
            status_code = 400,
            detail = f"Unknown provider type: {payload.provider_type}",
        )

    if payload.provider_type == "claude_agent":
        status = await _owner_claude_agent_status(via_api_key)
        if not status["ready"]:
            return ProviderTestResult(success = False, message = status["message"])
        return ProviderTestResult(
            success = True,
            message = f"Signed in ({status['account']}), Claude Code {status['version']}.",
        )

    if payload.provider_type == "github_copilot":
        api_key = await github_copilot_auth.resolve_access(
            payload.provider_id,
            payload.encrypted_api_key,
            allow_saved_key = not via_api_key,
        )
    else:
        api_key = resolve_provider_api_key_or_400(
            payload.provider_id,
            payload.encrypted_api_key,
            allow_saved_key = not via_api_key,
        )

    base_url = provider_base_url_for_key(
        payload.provider_type, payload.base_url or info["base_url"], api_key
    )
    if payload.provider_type == "custom":
        if not base_url:
            return ProviderTestResult(
                success = False,
                message = "Connection failed: Base URL is required for custom providers.",
                models_count = None,
                error_kind = "invalid_url",
            )
    try:
        base_url = await asyncio.to_thread(validate_provider_base_url, base_url)
    except ValueError as exc:
        return ProviderTestResult(
            success = False,
            message = f"Connection failed: {exc}",
            models_count = None,
            error_kind = "invalid_url",
        )

    client = await asyncio.to_thread(
        ExternalProviderClient,
        provider_type = payload.provider_type,
        base_url = base_url,
        api_key = api_key,
        api_type = payload.api_type,
        extra_headers = _request_extra_headers(payload, via_api_key),
        timeout = _PROVIDER_CONNECTIVITY_TIMEOUT_SECONDS,
    )

    if shared:
        # Others learn only reachability: no model probe, no upstream error text (it can quote the URL).
        try:
            if answers_decisions_only(payload.provider_type, payload.api_type):
                await client.list_decision_models()
            elif provider_probes_with_chat(payload.provider_type, base_url):
                # No model list to read, so a listing would fail even when the chat works.
                saved = (providers_db.get_provider(payload.provider_id) or {}).get("models") or []
                model = payload.model_id if payload.model_id in saved else next(iter(saved), "")
                if not (await _test_by_chat(client, model, base_url)).success:
                    raise RuntimeError("chat check failed")
            elif payload.provider_type == "openrouter":
                await client.verify_models_endpoint_lightweight()
            else:
                await client.list_models()
        except Exception:
            return ProviderTestResult(
                success = False,
                message = "Connection failed. Ask the owner to check this provider.",
                models_count = None,
            )
        finally:
            await client.close()
        return ProviderTestResult(
            success = True, message = "Connected successfully.", models_count = None
        )

    try:
        if answers_decisions_only(payload.provider_type, payload.api_type):
            return await _test_decision_connectivity(client, (payload.model_id or "").strip())
        if payload.provider_type == "custom":
            return await _test_custom_provider_connectivity(
                client, payload.model_id or "", payload.api_type, base_url
            )
        if provider_probes_with_chat(payload.provider_type, base_url):
            return await _test_by_chat(client, (payload.model_id or "").strip(), base_url)
        if info.get("model_list_mode") == "curated":
            await client.verify_models_endpoint_lightweight()
            if payload.provider_type in _KEY_CHECKED_PROVIDERS and await client.api_key_rejected():
                return ProviderTestResult(
                    success = False,
                    message = f"Connection failed: {_API_KEY_REJECTED}",
                    error_kind = "auth",
                )
            return ProviderTestResult(
                success = True,
                message = (
                    "Connected successfully. Full model list is not fetched for this provider — "
                    "use suggestions and manual model IDs in the dialog."
                ),
                models_count = None,
            )
        if payload.provider_type == "openrouter":
            await client.verify_models_endpoint_lightweight()
        models = await client.list_models()
        if payload.provider_type in _KEY_CHECKED_PROVIDERS and await client.api_key_rejected():
            return ProviderTestResult(
                success = False,
                message = f"Connection failed: {_API_KEY_REJECTED}",
                error_kind = "auth",
            )
        return ProviderTestResult(
            success = True,
            message = f"Connected successfully. Found {len(models)} model(s).",
            models_count = len(models),
        )
    except Exception as exc:
        _log_provider_failure("providers.test_failed", exc, provider_type = payload.provider_type)
        return ProviderTestResult(
            success = False,
            message = (
                f"Connection failed: {_provider_error_detail(exc, base_url, listing_models = True)}"
            ),
            models_count = None,
            error_kind = _provider_error_kind(exc, listing_models = True),
        )
    finally:
        await client.close()


_MODEL_CAPABILITY_CACHE_TTL_SECONDS = 3600.0
_model_capability_cache: dict[str, tuple[float, list[dict]]] = {}


_MODEL_CATALOG_TTL_SECONDS = 24 * 3600.0
_model_catalog_cache: dict | None = None


def _model_catalog_cache_path():
    return cache_root() / "model_catalog.json"


def _read_model_catalog_file() -> dict | None:
    try:
        data = json.loads(_model_catalog_cache_path().read_text(encoding = "utf-8"))
    except (OSError, ValueError):
        return None
    if (
        isinstance(data, dict)
        and isinstance(data.get("providers"), dict)
        and isinstance(data.get("fetched_at"), (int, float))
    ):
        return data
    return None


def _write_model_catalog_file(data: dict) -> None:
    try:
        path = _model_catalog_cache_path()
        path.parent.mkdir(parents = True, exist_ok = True)
        path.write_text(json.dumps(data), encoding = "utf-8")
    except OSError as exc:
        logger.warning("providers.model_catalog_cache_write_failed", error = str(exc))


def cached_catalog_models() -> dict[str, list[str]]:
    global _model_catalog_cache
    if _model_catalog_cache is None:
        _model_catalog_cache = _read_model_catalog_file()
    return (_model_catalog_cache or {}).get("models") or {}


def cached_catalog_prices() -> tuple[dict[str, dict[str, dict]], float | None]:
    global _model_catalog_cache
    if _model_catalog_cache is None:
        _model_catalog_cache = _read_model_catalog_file()
    prices = (_model_catalog_cache or {}).get("prices")
    return (prices, _model_catalog_cache["fetched_at"]) if isinstance(prices, dict) else ({}, None)


def cached_catalog_model_context(namespace: str, model: str) -> int | None:
    global _model_catalog_cache
    if _model_catalog_cache is None:
        _model_catalog_cache = _read_model_catalog_file()
    bucket = ((_model_catalog_cache or {}).get("providers") or {}).get(namespace) or {}
    entry = bucket.get(model.strip().lower()) if isinstance(bucket, dict) else None
    entry = entry if isinstance(entry, dict) else {}
    limits = [
        v for v in (entry.get("input_tokens"), entry.get("context")) if isinstance(v, int) and v > 0
    ]
    return min(limits, default = None)


_NAME_INDEX_NAMESPACES = (
    "openrouter",
    "huggingface",
    "lmstudio",
    "ollama",
    "openai",
    "deepseek",
    "qwen",
    "kimi",
    "mistral",
    "gemini",
    "anthropic",
)


def _chat_catalog_contexts(namespace: str) -> dict[str, int | None]:
    # Mirrors snapshotNamespace in model-catalog.ts.
    bundled = MODEL_CATALOG_CONTEXTS.get(namespace) or {}
    served = ((_model_catalog_cache or {}).get("providers") or {}).get(namespace)
    if not isinstance(served, dict):
        return bundled
    merged = dict(bundled)
    for model_id, entry in served.items():
        context = entry.get("context") if isinstance(entry, dict) else None
        valid = isinstance(context, int) and not isinstance(context, bool) and context > 0
        merged[model_id] = context if valid else bundled.get(model_id)
    return merged


def _bare_model_name(model: str) -> str:
    name = model.strip().lower().split("/")[-1].removesuffix(".gguf")
    if name.find(":") > 0:
        name = name.split(":", 1)[0]
    return re.sub(r"-(?:ud-)?(?:i?q\d[a-z0-9_]*|f16|bf16|fp16|fp8)$", "", name)


def _model_family(name: str) -> str:
    return "-".join(
        part for part in name.split("-") if not re.fullmatch(r"\d+(?:\.\d+)?[bm]|a\d+b", part)
    )


def _context_by_name(model: str) -> int | None:
    names: dict[str, int | None] = {}
    families: dict[str, int | None] = {}
    for namespace in _NAME_INDEX_NAMESPACES:
        for model_id, context in _chat_catalog_contexts(namespace).items():
            name = _bare_model_name(model_id)
            names.setdefault(name, context)
            if (family := _model_family(name)) != name:
                families.setdefault(family, context)
    name = _bare_model_name(model)
    return names[name] if name in names else families.get(_model_family(name))


def cached_catalog_chat_context(provider_type: str, model: str) -> int | None:
    # Mirrors resolveModelCatalogEntry in model-catalog.ts.
    global _model_catalog_cache
    if _model_catalog_cache is None:
        _model_catalog_cache = _read_model_catalog_file()
    namespace = {"openai_codex": "openai", "qwencloud": "qwen"}.get(provider_type, provider_type)
    contexts = _chat_catalog_contexts(namespace)
    candidates = catalog_lookup_ids(provider_type, model)
    if provider_type == "ollama" and candidates and candidates[0].find(":") > 0:
        candidates.append(candidates[0].split(":", 1)[0])
    for candidate in candidates:
        if candidate in contexts:
            return contexts[candidate]
    if provider_type != "ollama" or not candidates or "instruct" in model.lower():
        return None
    base = candidates[-1]
    for model_id, context in contexts.items():
        if (model_id.split(":", 1)[0] if model_id.find(":") > 0 else model_id) == base:
            return context
    return _context_by_name(model)


def cached_catalog_model_inputs(namespace: str, model: str) -> list[str] | None:
    global _model_catalog_cache
    if _model_catalog_cache is None:
        _model_catalog_cache = _read_model_catalog_file()
    bucket = ((_model_catalog_cache or {}).get("providers") or {}).get(namespace) or {}
    for candidate in catalog_lookup_ids(namespace, model):
        entry = bucket.get(candidate)
        inputs = entry.get("input") if isinstance(entry, dict) else None
        if isinstance(inputs, list):
            return inputs
    return None


async def _fetch_models_dev_catalog() -> dict:
    from core.inference.external_provider import _client

    response = await _client().get(MODELS_DEV_URL, timeout = 20.0)
    response.raise_for_status()
    raw = response.json()
    return {
        "fetched_at": time.time(),
        "providers": trim_models_dev_catalog(raw),
        "models": models_dev_chat_models(raw),
        "prices": catalog_prices(raw),
    }


@router.get("/model-catalog", response_model = ModelCatalogResponse)
async def get_model_catalog(_current_subject: str = Depends(get_current_subject)):
    global _model_catalog_cache
    cached = _model_catalog_cache or _read_model_catalog_file()
    if (
        cached is not None
        and "models" in cached
        and "prices" in cached
        and time.time() - cached["fetched_at"] < _MODEL_CATALOG_TTL_SECONDS
    ):
        _model_catalog_cache = cached
        return cached
    try:
        fresh = await _fetch_models_dev_catalog()
    except Exception as exc:
        logger.warning("providers.model_catalog_refresh_failed", error = str(exc))
        if cached is not None:
            _model_catalog_cache = cached
            return cached
        raise HTTPException(
            status_code = 503, detail = "The model catalog is unavailable offline."
        ) from None
    # A retired model leaves models.dev, but its past usage still needs a price.
    for kind, known in ((cached or {}).get("prices") or {}).items():
        fresh["prices"][kind] = {**known, **fresh["prices"].get(kind, {})}
    _model_catalog_cache = fresh
    _write_model_catalog_file(fresh)
    return fresh


@router.post("/model-capabilities", response_model = list[ProviderModelCapabilityInfo])
async def list_provider_model_capabilities(
    payload: ProviderModelsRequest,
    _current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    shared_models = _shared_target_models(payload)
    capabilities = await _list_model_capabilities(payload, via_api_key)
    if shared_models is not None:
        capabilities = [entry for entry in capabilities if entry.get("id", "") in shared_models]
    return capabilities


@router.post("/custom-engine", response_model = CustomEngineInfo)
async def detect_custom_engine(
    payload: ProviderModelsRequest,
    _current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    payload = _bind_saved_provider_target(payload)
    if payload.provider_type != "custom" or payload.api_type != "chat_completions":
        return CustomEngineInfo()
    engine, records = await _list_model_capabilities(payload, via_api_key, detect = True)
    return CustomEngineInfo(
        engine = engine and engine.name,
        style = engine and engine.style,
        reasoning = any(record["reasoning"] for record in records),
    )


async def _list_model_capabilities(
    payload: ProviderModelsRequest,
    via_api_key: bool,
    detect: bool = False,
):
    payload = _bind_saved_provider_target(payload)
    info = get_connectable_provider_info(payload.provider_type)
    if info is None:
        raise HTTPException(
            status_code = 400,
            detail = f"Unknown provider type: {payload.provider_type}",
        )
    if payload.provider_type not in MODEL_CAPABILITY_PROVIDERS:
        return []

    api_key = resolve_provider_api_key_or_400(
        payload.provider_id,
        payload.encrypted_api_key,
        allow_saved_key = not via_api_key,
    )
    base_url = payload.base_url or info["base_url"]
    try:
        base_url = await asyncio.to_thread(validate_provider_base_url, base_url)
    except ValueError as exc:
        raise HTTPException(status_code = 400, detail = str(exc)) from None

    # Per credential: one key's model list is not another caller's.
    extra_headers = _request_extra_headers(payload, via_api_key)
    key_digest = hashlib.sha256(
        json.dumps([api_key or "", extra_headers], sort_keys = True).encode("utf-8")
    ).hexdigest()[:16]
    cache_key = f"{payload.provider_type}\n{base_url}\n{key_digest}"
    cached = _model_capability_cache.get(cache_key)
    if cached is not None and time.monotonic() - cached[0] < _MODEL_CAPABILITY_CACHE_TTL_SECONDS:
        return cached[1]

    client = await asyncio.to_thread(
        ExternalProviderClient,
        provider_type = payload.provider_type,
        base_url = base_url,
        api_key = api_key,
        api_type = payload.api_type,
        extra_headers = extra_headers,
        timeout = 15.0,
    )
    try:
        if payload.provider_type in ("llama_cpp", "vllm", "unsloth_studio"):
            return await client.served_model_capabilities()
        if payload.provider_type == "custom" and payload.api_type != "responses":
            # A self-hosted server can restart with other levels, so this answer is not kept.
            models = await client.list_models()
            engine, records = await CustomEngineReader(client).capabilities(models)
            return (engine, records) if detect else with_unstated(engine, records, models)
        models = await client.list_models()
    except Exception as exc:
        raise log_and_http_error(
            exc,
            502,
            f"Failed to list model capabilities from {payload.provider_type}.",
            event = "providers.list_model_capabilities_failed",
            log = logger,
        )
    finally:
        await client.close()
    capabilities = provider_model_capabilities(payload.provider_type, models)
    if capabilities and payload.provider_type != "custom":
        now = time.monotonic()
        for key in [
            key
            for key, (stored_at, _) in _model_capability_cache.items()
            if now - stored_at >= _MODEL_CAPABILITY_CACHE_TTL_SECONDS
        ]:
            del _model_capability_cache[key]
        _model_capability_cache[cache_key] = (now, capabilities)
    return capabilities


def _model_capability_names(model: dict) -> Optional[list[str]]:
    # Another server's shape under this key must not fail the listing's validation.
    values = model.get("capabilities")
    if not isinstance(values, list):
        return None
    return [name for name in values if isinstance(name, str) and name]


def _model_field(model, key: str):
    return model.get(key) if isinstance(model, dict) else getattr(model, key, None)


async def _claude_agent_model_infos() -> list[ProviderModelInfo]:
    from core.inference import claude_agent

    lister = getattr(claude_agent, "claude_agent_models", None)
    if lister is None:
        return []
    models = lister()
    if inspect.isawaitable(models):
        models = await models
    infos = []
    for model in models or []:
        model_id = model if isinstance(model, str) else _model_field(model, "id")
        if not isinstance(model_id, str) or not model_id:
            continue
        display_name = None if isinstance(model, str) else _model_field(model, "display_name")
        context_window = None if isinstance(model, str) else _model_field(model, "context_window")
        infos.append(
            ProviderModelInfo(
                id = model_id,
                display_name = display_name or model_id,
                context_length = context_window if isinstance(context_window, int) else None,
                owned_by = "anthropic",
            )
        )
    return infos


def _ollama_embedding_only(model: dict) -> bool:
    names = _model_capability_names(model) or []
    return "embedding" in names and "completion" not in names


async def _catalog_window(row: dict, model: str, request: Optional[Request]) -> Optional[int]:
    # A hosted listing needs the key: same gate as the chat path (UI session or the `unsloth start` key).
    from routes.inference import _request_may_use_saved_provider_key
    from routes.provider_credentials import provider_config_guard

    if request is None or not _request_may_use_saved_provider_key(request):
        return None
    async with provider_config_guard(row["id"], shared_by_owner = bool(row.get("shared_by_owner"))):
        api_key = await asyncio.to_thread(credential_secrets.get_provider_api_key, row["id"])
        if not api_key:
            return None
        headers = row.get("extra_headers")
        try:
            client = await asyncio.to_thread(
                ExternalProviderClient,
                provider_type = row["provider_type"],
                base_url = row["base_url"],
                api_key = api_key,
                api_type = row.get("api_type", "chat_completions"),
                **({"extra_headers": headers} if headers else {}),
            )
        except ValueError as exc:
            raise HTTPException(status_code = 400, detail = str(exc)) from None
    return await client.catalog_context_window(model)


@router.post("/{provider_id}/served-window")
async def load_served_window(
    provider_id: str,
    model: str,
    request: Request = None,
):
    row = providers_db.get_provider(provider_id)
    if row is None or not row["is_enabled"] or model not in (row.get("models") or []):
        raise HTTPException(status_code = 404, detail = "Connection model not found")
    if row["provider_type"] in _CATALOG_WINDOW_PROVIDERS:
        listed = await _catalog_window(row, model, request)
        return {
            "context_length": listed or cached_catalog_model_context(row["provider_type"], model)
        }
    if row["provider_type"] not in _SERVED_WINDOW_PROVIDERS:
        # A hosted provider whose listing has no window (OpenAI): the daily models.dev catalog.
        return {"context_length": cached_catalog_model_context(row["provider_type"], model)}
    try:
        # The saved key and headers stay with the chat path; a keyed server just reports nothing.
        client = await asyncio.to_thread(
            ExternalProviderClient,
            provider_type = row["provider_type"],
            base_url = row["base_url"],
            api_key = "",
            api_type = row.get("api_type", "chat_completions"),
        )
    except ValueError as exc:
        raise HTTPException(status_code = 400, detail = str(exc)) from None
    if row["provider_type"] != "ollama":
        return {"context_length": await client.served_context_window(model)}
    try:
        return {"context_length": await client.load_ollama_window(model)}
    except (httpx.HTTPError, ValueError) as exc:
        logger.info("providers.ollama_load_failed", error = repr(exc))
        return {"context_length": None}


async def chat_served_window(provider_id: str, model: str, thread_id: str, request: Request):
    from routes.inference import _request_may_use_saved_provider_key

    row = await asyncio.to_thread(providers_db.get_provider, provider_id)
    if row is None or row["provider_type"] not in _SERVED_WINDOW_PROVIDERS:
        return None
    api_key, headers = "", None
    if _request_may_use_saved_provider_key(request):
        async with provider_config_guard(
            row["id"], shared_by_owner = bool(row.get("shared_by_owner"))
        ):
            row = await asyncio.to_thread(providers_db.get_provider, provider_id)
            if row is None or row["provider_type"] not in _SERVED_WINDOW_PROVIDERS:
                return None
            try:
                api_key = await asyncio.to_thread(
                    credential_secrets.get_provider_api_key, row["id"], strict = True
                )
            except EncryptionUnavailable:
                return None
        headers = row.get("extra_headers")
    try:
        client = await asyncio.to_thread(
            ExternalProviderClient,
            provider_type = row["provider_type"],
            base_url = row["base_url"],
            api_key = api_key or "",
            api_type = row.get("api_type", "chat_completions"),
            **({"extra_headers": headers} if headers else {}),
        )
    except ValueError:
        return None
    if headers:
        client.set_header_context(thread_id, model)
    return await client.served_context_window(model)


def _listed_display_name(model: dict) -> str:
    """The provider's own name (Anthropic ``display_name``, Gemini ``displayName``), else the id."""
    name = model.get("display_name")
    return name.strip() if isinstance(name, str) and name.strip() else model.get("id", "")


@router.post("/models", response_model = list[ProviderModelInfo])
async def list_provider_models(
    payload: ProviderModelsRequest,
    _current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    """
    List models available from an external provider.

    An explicit encrypted key takes precedence over the saved provider key.
    """

    shared_models = _shared_target_models(payload)
    payload = _bind_saved_provider_target(payload)
    info = get_connectable_provider_info(payload.provider_type)
    if info is None:
        raise HTTPException(
            status_code = 400,
            detail = f"Unknown provider type: {payload.provider_type}",
        )

    if payload.provider_type == "claude_agent":
        _require_claude_agent_access(via_api_key)
        listed = await _claude_agent_model_infos()
        if listed:
            return [m for m in listed if shared_models is None or m.id in shared_models]

    if payload.provider_type == "github_copilot":
        api_key = await github_copilot_auth.resolve_access(
            payload.provider_id,
            payload.encrypted_api_key,
            allow_saved_key = not via_api_key,
        )
    else:
        api_key = resolve_provider_api_key_or_400(
            payload.provider_id,
            payload.encrypted_api_key,
            allow_saved_key = not via_api_key,
        )

    if info.get("model_list_mode") == "curated":
        return [
            ProviderModelInfo(
                id = m,
                display_name = m,
                context_length = None,
                owned_by = None,
            )
            for m in info.get("default_models", [])
            if shared_models is None or m in shared_models
        ]

    base_url = provider_base_url_for_key(
        payload.provider_type, payload.base_url or info["base_url"], api_key
    )
    try:
        base_url = await asyncio.to_thread(validate_provider_base_url, base_url)
    except ValueError as exc:
        raise HTTPException(status_code = 400, detail = str(exc)) from None

    client = await asyncio.to_thread(
        ExternalProviderClient,
        provider_type = payload.provider_type,
        base_url = base_url,
        api_key = api_key,
        api_type = payload.api_type,
        extra_headers = _request_extra_headers(payload, via_api_key),
        timeout = 15.0,
    )

    if answers_decisions_only(payload.provider_type, payload.api_type):
        try:
            ids = await client.list_decision_models()
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            if status in (401, 403):
                raise HTTPException(
                    status_code = 502, detail = f"The server refused the API key (HTTP {status})."
                ) from None
            if status not in (404, 405):
                raise HTTPException(
                    status_code = 502,
                    detail = f"The server answered HTTP {status} when asked for its models.",
                ) from None
            ids = []
        except httpx.HTTPError:
            raise HTTPException(
                status_code = 502, detail = "Couldn't reach the server. Check the base URL."
            ) from None
        except ValueError:
            ids = []
        return [
            ProviderModelInfo(id = m, display_name = m, context_length = None, owned_by = None)
            for m in ids
            if shared_models is None or m in shared_models
        ]

    try:
        models = await client.list_models()
        # Model-id filters only apply on the vendor's own host; proxies and Azure use other names.
        _NATIVE_HOSTS = {
            "gemini": ("generativelanguage.googleapis.com", "aiplatform.googleapis.com"),
            "openai": ("api.openai.com",),
        }
        apply_registry_model_filters = True
        native_hosts = _NATIVE_HOSTS.get(payload.provider_type)
        if native_hosts is not None:
            try:
                from urllib.parse import urlparse as _urlparse
                _host = (_urlparse(base_url).hostname or "").lower()
            except Exception:
                _host = ""
            apply_registry_model_filters = _host in native_hosts

        if apply_registry_model_filters:
            allow_prefixes = info.get("model_id_allow_prefixes")
            if allow_prefixes is not None:
                prefix_tuple = tuple(str(p) for p in allow_prefixes if str(p))
                if prefix_tuple:
                    models = [m for m in models if m.get("id", "").startswith(prefix_tuple)]
            allowlist = info.get("model_id_allowlist")
            if allowlist is not None:
                models = [m for m in models if allowlist.match(m.get("id", ""))]
            deny_exact = info.get("model_id_deny_exact")
            if deny_exact is not None:
                deny_ids = {str(m) for m in deny_exact if str(m)}
                if deny_ids:
                    models = [m for m in models if m.get("id", "") not in deny_ids]
            denylist = info.get("model_id_denylist")
            if denylist is not None:
                models = [m for m in models if not denylist.search(m.get("id", ""))]
        if payload.provider_type == "ollama":
            models = [m for m in models if not _ollama_embedding_only(m)]
        if shared_models is not None:
            models = [m for m in models if m.get("id", "") in shared_models]
        limit = info.get("model_id_limit")
        if isinstance(limit, int) and limit > 0:
            newest = provider_default_models(payload.provider_type, cached_catalog_models())
            # The server does not sort: keep saved models (the form drops omitted ones), then catalog ones.
            saved = set()
            if payload.provider_id:
                saved = set(
                    (providers_db.get_provider(payload.provider_id) or {}).get("models") or []
                )
            models.sort(key = lambda m: (m.get("id", "") not in saved, m.get("id", "") not in newest))
            models = models[:limit]
        return [
            ProviderModelInfo(
                id = m.get("id", ""),
                display_name = _listed_display_name(m),
                context_length = reported_listing_window(m, models)
                or m.get("context_length")
                or m.get("context_window"),
                owned_by = m.get("owned_by"),
                capabilities = _model_capability_names(m),
            )
            for m in models
        ]
    except Exception as exc:
        _log_provider_failure(
            "providers.list_models_failed", exc, provider_type = payload.provider_type
        )
        detail = _known_provider_error(exc, base_url, listing_models = True)
        raise HTTPException(
            status_code = 502,
            detail = detail or f"Failed to list models from {payload.provider_type}.",
        ) from None
    finally:
        await client.close()


@router.get("/{provider_id}/speech-models", response_model = list[ProviderSpeechModelInfo])
async def list_openai_speech_models(
    provider_id: str, via_api_key: bool = Depends(authenticated_via_api_key)
):
    """List supported, active speech models from the saved OpenAI project's live catalog."""
    require_ui_session(via_api_key)
    config = await asyncio.to_thread(providers_db.get_provider, provider_id)
    if config is None:
        raise HTTPException(status_code = 404, detail = "Connection not found.")
    if not config["is_enabled"]:
        raise HTTPException(status_code = 400, detail = "Connection is disabled.")
    base_url = config["base_url"] or get_base_url("openai") or ""
    if not is_direct_openai_speech_provider(config["provider_type"], base_url):
        raise HTTPException(status_code = 400, detail = "This requires a direct OpenAI connection.")
    try:
        base_url = await asyncio.to_thread(validate_provider_base_url, base_url)
    except ValueError as exc:
        raise HTTPException(status_code = 400, detail = str(exc)) from None

    shared = bool(config.get("shared_by_owner"))
    allowed = set(config.get("models") or []) if shared else None
    if allowed is not None and allowed.isdisjoint(OPENAI_SPEECH_MODEL_MAX_SPEEDS):
        return []
    async with provider_config_guard(provider_id, shared_by_owner = shared):
        # Keep the saved key and extra headers bound to the checked endpoint across edits.
        api_key = await asyncio.to_thread(resolve_provider_api_key_or_400, provider_id, None)
        if await asyncio.to_thread(providers_db.get_provider, provider_id) != config:
            raise HTTPException(status_code = 409, detail = "Connection changed. Try again.")
    if not api_key:
        raise HTTPException(status_code = 400, detail = "Save an OpenAI API key on the connection.")

    client = await asyncio.to_thread(
        ExternalProviderClient,
        provider_type = "openai",
        base_url = base_url,
        api_key = api_key,
        extra_headers = config.get("extra_headers"),
        timeout = _PROVIDER_CONNECTIVITY_TIMEOUT_SECONDS,
    )
    try:
        models = await client.list_models()
    except (httpx.HTTPError, ValueError) as exc:
        detail = _known_provider_error(exc, base_url, listing_models = True)
        raise HTTPException(
            status_code = 502, detail = detail or "Failed to list OpenAI speech models."
        ) from None
    finally:
        await client.close()

    if await asyncio.to_thread(providers_db.get_provider, provider_id) != config:
        raise HTTPException(status_code = 409, detail = "Connection changed. Try again.")
    today = datetime.now(timezone.utc).date()
    speech = {}
    for entry in models:
        model = entry.get("id")
        if not isinstance(model, str) or model not in OPENAI_SPEECH_MODEL_MAX_SPEEDS:
            continue
        if allowed is not None and model not in allowed:
            continue
        raw_shutdown_date = entry.get("shutdown_date")
        shutdown_date = None
        if isinstance(raw_shutdown_date, str):
            try:
                shutdown_date = date.fromisoformat(raw_shutdown_date)
            except ValueError:
                pass
        if shutdown_date is not None and shutdown_date <= today:
            continue
        speech[model] = ProviderSpeechModelInfo(
            id = model,
            max_speed = OPENAI_SPEECH_MODEL_MAX_SPEEDS[model],
            shutdown_date = shutdown_date.isoformat() if shutdown_date else None,
        )
    return list(speech.values())


@router.get("/{provider_id}/voices", response_model = list[ProviderVoiceInfo])
async def list_connection_voices(
    provider_id: str,
    model: Optional[str] = Query(None, max_length = 1000),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    require_ui_session(via_api_key)
    config = await asyncio.to_thread(providers_db.get_provider, provider_id)
    if config is None:
        raise HTTPException(status_code = 404, detail = "Connection not found.")
    if not config["is_enabled"]:
        raise HTTPException(status_code = 400, detail = "Connection is disabled.")
    base_url = config["base_url"] or get_base_url(config["provider_type"]) or ""
    if is_direct_openai_speech_provider(config["provider_type"], base_url):
        voices = openai_speech_voices((model or "").strip())
        return [ProviderVoiceInfo(id = voice, name = voice) for voice in voices]
    if not base_url:
        return []
    try:
        base_url = await asyncio.to_thread(validate_provider_base_url, base_url)
    except ValueError as exc:
        raise HTTPException(status_code = 400, detail = str(exc)) from None

    model = (model or "").strip() or None
    account_access.require_connection_model_allowed(config, model)
    shared = bool(config.get("shared_by_owner"))
    async with provider_config_guard(provider_id, shared_by_owner = shared):
        # Keep the saved key and extra headers bound to the checked endpoint across edits.
        api_key = await asyncio.to_thread(resolve_provider_api_key_or_400, provider_id, None)
        if await asyncio.to_thread(providers_db.get_provider, provider_id) != config:
            raise HTTPException(status_code = 409, detail = "Connection changed. Try again.")
    client = await asyncio.to_thread(
        ExternalProviderClient,
        provider_type = config["provider_type"],
        base_url = base_url,
        api_key = api_key,
        extra_headers = config.get("extra_headers"),
        timeout = _PROVIDER_CONNECTIVITY_TIMEOUT_SECONDS,
    )
    try:
        voices = await client.list_voices(model, require_clone = shared)
    finally:
        await client.close()
    if await asyncio.to_thread(providers_db.get_provider, provider_id) != config:
        raise HTTPException(status_code = 409, detail = "Connection changed. Try again.")
    return [ProviderVoiceInfo(**voice) for voice in voices]


async def _server_models(
    provider_id: str,
    via_api_key: bool,
    action: str | None = None,
    model: str = "",
) -> dict:
    require_ui_session(via_api_key)
    if account_access.managed_account():
        raise HTTPException(
            status_code = 403, detail = "Only the installation owner can manage a server's models."
        )
    config = await asyncio.to_thread(_own_provider_or_error, provider_id)
    if not config["is_enabled"]:
        raise HTTPException(status_code = 400, detail = "Connection is disabled.")
    if config["provider_type"] not in SERVER_MODEL_PROVIDERS or not config["base_url"]:
        return {}
    async with provider_config_guard(provider_id):
        # Keep the key and extra headers bound to the saved endpoint across edits.
        api_key = await asyncio.to_thread(resolve_provider_api_key_or_400, provider_id, None)
        if await asyncio.to_thread(providers_db.get_provider, provider_id) != config:
            raise HTTPException(status_code = 409, detail = "Connection changed. Try again.")
    base_url = config["base_url"]
    try:
        client = await asyncio.to_thread(
            ExternalProviderClient,
            provider_type = config["provider_type"],
            base_url = base_url,
            api_key = api_key,
            api_type = config.get("api_type", "chat_completions"),
            extra_headers = config.get("extra_headers"),
        )
    except ValueError as exc:
        raise HTTPException(status_code = 400, detail = str(exc)) from None
    server = ServerModels(client)
    try:
        if action == "load":
            return await server.load(model)
        if action == "unload":
            return await server.unload(model)
        return await server.state()
    except UnknownServerModel:
        raise HTTPException(
            status_code = 404, detail = "The server does not list this model."
        ) from None
    except httpx.HTTPError as exc:
        detail = _known_provider_error(exc, base_url)
        if detail is None and isinstance(exc, httpx.HTTPStatusError):
            detail = f"The server answered HTTP {exc.response.status_code}."
        logger.warning(
            "providers.server_models_failed", action = action, error_type = type(exc).__name__
        )
        raise HTTPException(
            status_code = 502, detail = detail or "Couldn't reach the server."
        ) from None


@router.get("/{provider_id}/server-models", response_model = ProviderServerModels)
async def list_server_models(
    provider_id: str, via_api_key: bool = Depends(authenticated_via_api_key)
):
    return await _server_models(provider_id, via_api_key)


@router.post("/{provider_id}/server-models/load", response_model = ProviderServerModels)
async def load_server_model(
    provider_id: str,
    payload: ProviderServerModelRequest,
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    return await _server_models(provider_id, via_api_key, "load", payload.model)


@router.post("/{provider_id}/server-models/unload", response_model = ProviderServerModels)
async def unload_server_model(
    provider_id: str,
    payload: ProviderServerModelRequest,
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    return await _server_models(provider_id, via_api_key, "unload", payload.model)


router.include_router(github_copilot_auth.router)
