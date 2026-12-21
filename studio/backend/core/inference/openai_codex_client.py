# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Fixed-host ChatGPT Codex Responses transport and SSE normalization."""

from __future__ import annotations

import asyncio

from contextlib import asynccontextmanager
import hashlib
import json
import os
import re
import secrets
import threading
import time
import unicodedata
from pathlib import Path
from typing import Any, AsyncGenerator, Awaitable, Callable
from urllib.parse import urlparse

import httpx

from core.inference.http_stream import aiter_sse_lines
from core.inference.message_content import content_to_text
from core.inference import openai_codex_auth as codex_auth
from core.inference.openai_codex_auth import (
    OPENAI_CODEX_CLIENT_VERSION,
    OPENAI_CODEX_COMPATIBILITY_INSTRUCTIONS,
    OPENAI_CODEX_MODELS_URL,
    OPENAI_CODEX_ORIGINATOR,
    OPENAI_CODEX_RELEASE_URL,
    OPENAI_CODEX_RESPONSES_URL,
    OPENAI_CODEX_USER_AGENT,
    CodexReauthorizationRequired,
)
from core.inference.openai_responses_shared import (
    normalize_function_schema,
    responses_function_call,
    responses_function_output,
    response_event_type,
    responses_usage_to_chat,
)
from utils.paths.storage_roots import cache_root


class CodexTransportError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        status: int = 502,
        metadata: dict[str, Any] | None = None,
    ):
        super().__init__(message)
        self.status = status
        self.metadata = metadata or {}


class CodexReauthorizationError(CodexTransportError):
    pass


class CodexQuotaError(CodexTransportError):
    pass


def _codex_call_id(value: Any) -> str | None:
    """Return a stable Responses-compatible call ID (the API caps IDs at 64 chars)."""
    if not isinstance(value, str) or not value:
        return None
    if len(value) <= 64:
        return value
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:32]
    return f"{value[:31]}_{digest}"


def _responses_input(messages: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    """Translate chat history to the Responses input shape used by Pi/Codex."""
    instructions = [OPENAI_CODEX_COMPATIBILITY_INSTRUCTIONS]
    items: list[dict[str, Any]] = []
    assistant_index = 0
    for message in messages:
        role, content = message.get("role"), message.get("content", "")
        if role == "system":
            if isinstance(content, str) and content:
                instructions.append(content)
            elif isinstance(content, list):
                instructions.extend(
                    part["text"]
                    for part in content
                    if isinstance(part, dict)
                    and part.get("type") in ("text", "input_text")
                    and isinstance(part.get("text"), str)
                    and part["text"]
                )
            continue
        if role == "tool":
            call_id = _codex_call_id(message.get("tool_call_id"))
            if call_id:
                output = content if isinstance(content, str) else json.dumps(content)
                items.append(responses_function_output(call_id, output))
            continue
        if role == "assistant":
            extra = message.get("extra_content")
            for item in extra.get("openai_codex_reasoning", []) if isinstance(extra, dict) else []:
                if (
                    isinstance(item, dict)
                    and item.get("type") == "reasoning"
                    and isinstance(item.get("encrypted_content"), str)
                ):
                    replay = {
                        "type": "reasoning",
                        "encrypted_content": item["encrypted_content"],
                        "summary": item.get("summary", []),
                    }
                    if isinstance(item.get("id"), str):
                        replay["id"] = item["id"]
                    items.append(replay)
            function_calls: list[dict[str, Any]] = []
            for call in message.get("tool_calls") or []:
                function = call.get("function") if isinstance(call, dict) else None
                if isinstance(function, dict) and function.get("name"):
                    arguments = function.get("arguments", "")
                    if not isinstance(arguments, str):
                        arguments = json.dumps(arguments)
                    call_id = _codex_call_id(call.get("id"))
                    if call_id:
                        function_calls.append(
                            responses_function_call(call_id, function["name"], arguments)
                        )
            output_parts: list[dict[str, Any]] = []
            if isinstance(content, str) and content:
                output_parts.append({"type": "output_text", "text": content, "annotations": []})
            elif isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "text":
                        output_parts.append(
                            {"type": "output_text", "text": part.get("text", ""), "annotations": []}
                        )
            if output_parts:
                items.append(
                    {
                        "type": "message",
                        "id": f"msg_unsloth_{assistant_index}",
                        "role": "assistant",
                        "content": output_parts,
                        "status": "completed",
                    }
                )
                assistant_index += 1

            items.extend(function_calls)
            continue
        if role != "user":
            continue
        if isinstance(content, str):
            if content:
                items.append({"role": "user", "content": [{"type": "input_text", "text": content}]})
        elif isinstance(content, list):
            parts = []
            for part in content:
                if not isinstance(part, dict):
                    continue
                if part.get("type") == "text":
                    parts.append({"type": "input_text", "text": part.get("text", "")})
                elif part.get("type") == "image_url":
                    url = (part.get("image_url") or {}).get("url")
                    if url:
                        parts.append({"type": "input_image", "detail": "auto", "image_url": url})
            if parts:
                items.append({"role": "user", "content": parts})
    return "\n\n".join(instructions), items


def _chunk(
    completion_id: str,
    model: str,
    delta: dict[str, Any],
    finish_reason: str | None = None,
    usage: Any = None,
) -> str:
    body: dict[str, Any] = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    if usage is not None:
        body["usage"] = usage
    return "data: " + json.dumps(body, separators = (",", ":"))


def _needs_join_space(prev: str, nxt: str) -> bool:
    """A cut at a token boundary drops the next word's leading space; CJK and openers take none."""
    return (
        nxt.isalnum()
        and not prev.isspace()
        and prev not in "([{<\"'`/\\-_@#$"
        and unicodedata.east_asian_width(prev) not in "WF"
        and unicodedata.east_asian_width(nxt) not in "WF"
    )


def _estimated_tokens(text: str) -> float:
    ascii_chars = len(text.encode("ascii", "ignore"))
    return ascii_chars / 4 + len(text) - ascii_chars


def _create_http_client() -> httpx.AsyncClient:
    kwargs = {"timeout": httpx.Timeout(120.0, connect = 20.0), "follow_redirects": False}
    try:
        return httpx.AsyncClient(**kwargs)
    except (ImportError, ValueError) as exc:
        if "Unknown scheme for proxy URL" not in str(exc) and "socksio" not in str(exc):
            raise
        return httpx.AsyncClient(**kwargs, trust_env = False)


def _validated_responses_url() -> str:
    parsed = urlparse(OPENAI_CODEX_RESPONSES_URL)
    if (
        parsed.scheme != "https"
        or parsed.hostname != "chatgpt.com"
        or parsed.port is not None
        or parsed.path != "/backend-api/codex/responses"
        or parsed.query
        or parsed.fragment
        or parsed.username
        or parsed.password
    ):
        raise RuntimeError("ChatGPT Codex endpoint configuration is invalid.")
    return OPENAI_CODEX_RESPONSES_URL


def _validated_models_url() -> str:
    parsed = urlparse(OPENAI_CODEX_MODELS_URL)
    if (
        parsed.scheme != "https"
        or parsed.hostname != "chatgpt.com"
        or parsed.port is not None
        or parsed.path != "/backend-api/codex/models"
        or parsed.query
        or parsed.fragment
        or parsed.username
        or parsed.password
    ):
        raise RuntimeError("ChatGPT Codex model endpoint configuration is invalid.")
    return OPENAI_CODEX_MODELS_URL


_CLIENT_VERSION_ENV = "UNSLOTH_CODEX_CLIENT_VERSION"
_CLIENT_VERSION_TTL_SECONDS = 60 * 60
_CLIENT_VERSION_RETRY_SECONDS = 10 * 60
_CLIENT_VERSION_PATTERN = re.compile(r"(\d{1,4})\.(\d{1,4})\.(\d{1,4})")
_client_version_cache: tuple[float, str] | None = None


def _version_key(version: Any) -> tuple[int, ...] | None:
    match = _CLIENT_VERSION_PATTERN.fullmatch(version) if isinstance(version, str) else None
    return tuple(int(part) for part in match.groups()) if match else None


def _at_least_bundled(version: str | None) -> str:
    key = _version_key(version)
    return (
        version
        if key and key > _version_key(OPENAI_CODEX_CLIENT_VERSION)
        else OPENAI_CODEX_CLIENT_VERSION
    )


def _client_version_path() -> Path:
    return cache_root() / "codex_client_version.json"


def _saved_client_version() -> str | None:
    try:
        data = json.loads(_client_version_path().read_text(encoding = "utf-8"))
    except (OSError, ValueError):
        return None
    version = data.get("version") if isinstance(data, dict) else None
    return version if _version_key(version) else None


def _save_client_version(version: str) -> None:
    try:
        path = _client_version_path()
        path.parent.mkdir(parents = True, exist_ok = True)
        path.write_text(json.dumps({"version": version}), encoding = "utf-8")
    except OSError:
        pass


async def _latest_codex_release() -> str | None:
    try:
        client = _create_http_client()
        try:
            response = await client.get(
                OPENAI_CODEX_RELEASE_URL,
                headers = {"Accept": "application/json", "User-Agent": OPENAI_CODEX_USER_AGENT},
                timeout = 10.0,
            )
        finally:
            await client.aclose()
        latest = response.json().get("version") if response.status_code == 200 else None
    except (httpx.HTTPError, ValueError, AttributeError):
        return None
    return latest if _version_key(latest) else None


async def codex_client_version(*, force: bool = False) -> str:
    """Latest stable Codex CLI release, never below the bundled floor; ``force`` bypasses the cache."""
    global _client_version_cache
    override = os.environ.get(_CLIENT_VERSION_ENV, "").strip()
    if _version_key(override):
        return override
    now = time.time()
    if not force and _client_version_cache is not None and _client_version_cache[0] > now:
        return _client_version_cache[1]

    started = _client_version_cache
    latest = await _latest_codex_release()
    # An overlapping lookup may have stored a newer release during the await; never downgrade it.
    concurrent = _client_version_cache if _client_version_cache is not started else None
    if latest is None:
        if concurrent is not None:
            return concurrent[1]
        version = _at_least_bundled(started[1] if started else _saved_client_version())
        _client_version_cache = (now + _CLIENT_VERSION_RETRY_SECONDS, version)
        return version
    version = _at_least_bundled(latest)
    if concurrent is not None and _version_key(concurrent[1]) > _version_key(version):
        return concurrent[1]
    if version != _saved_client_version():
        _save_client_version(version)
    _client_version_cache = (now + _CLIENT_VERSION_TTL_SECONDS, version)
    return version


_MODELS_CACHE_TTL_SECONDS = 600
_MODELS_CACHE_MAX_ENTRIES = 32
_models_cache: dict[str, tuple[float, list[dict[str, Any]]]] = {}
# Outlives the cache TTL: a slug listed for this plan stays saveable afterwards.
_offered_models: dict[str, dict[str, dict[str, Any]]] = {}
# Which ChatGPT account each catalog belongs to; a rebind can change the plan's slugs.
_catalog_accounts: dict[str, str] = {}


def _normalize_subscription_model(item: Any) -> dict[str, Any] | None:
    if not isinstance(item, dict):
        return None
    slug = item.get("slug")
    if not isinstance(slug, str) or not slug or len(slug) > 128:
        return None
    display_name = item.get("display_name")
    context_window = item.get("context_window")
    modalities = item.get("input_modalities")
    # Tolerate scalars: or [] only covers falsy values, and a scalar raised TypeError that dropped the whole catalog
    levels = item.get("supported_reasoning_levels")
    efforts = [
        level["effort"]
        for level in (levels if isinstance(levels, list) else [])
        if isinstance(level, dict) and isinstance(level.get("effort"), str)
    ]
    tiers, speeds = item.get("service_tiers"), item.get("additional_speed_tiers")
    fast = (
        isinstance(tiers, list)
        and any(isinstance(tier, dict) and tier.get("id") == "priority" for tier in tiers)
        or (isinstance(speeds, list) and "fast" in speeds)
        if isinstance(tiers, list) or isinstance(speeds, list)
        else None
    )
    return {
        "id": slug,
        "display_name": display_name if isinstance(display_name, str) and display_name else slug,
        # bool is a subclass of int; reject JSON true as a context length.
        "context_length": (
            context_window
            if isinstance(context_window, int) and not isinstance(context_window, bool)
            else None
        ),
        "vision": "image" in modalities if isinstance(modalities, list) else None,
        "reasoning_efforts": efforts,
        **({} if fast is None else {"fast": fast}),
        # "hide" is presentation only; keep and mark so callers tell not-offered from not-on-plan.
        "listed": item.get("visibility") == "list",
    }


def cached_subscription_models(provider_id: str) -> list[dict[str, Any]] | None:
    entry = _models_cache.get(provider_id)
    if entry is None or entry[0] <= time.time():
        return None
    return entry[1]


def offered_subscription_model_ids(provider_id: str) -> set[str]:
    """Only slugs the picker offered; a catalog fetch must not make a hidden model invocable."""
    return {
        model_id
        for model_id, model in _offered_models.get(provider_id, {}).items()
        if model.get("listed")
    }


# Dropped on account change; must not read as "nothing fetched yet".
_stale_catalogs: set[str] = set()


# Per-connection ticket of the newest catalog read; an overtaken read cannot commit over it.
_catalog_requests: dict[str, int] = {}
# Global counter, never reissued, so popping a ticket safely retires in-flight reads.
_catalog_request_serial = 0
# Bumped by forget_subscription_models; retires reads still in the release lookup (before their ticket).
_catalog_generations: dict[str, int] = {}


def _begin_catalog_request(provider_id: str) -> int:
    global _catalog_request_serial
    _catalog_request_serial += 1
    _catalog_requests[provider_id] = _catalog_request_serial
    return _catalog_request_serial


def subscription_catalog_matches_account(provider_id: str, account_id: str | None) -> bool:
    """Catalog is per process but the OAuth bundle is shared, so another worker can rebind the account."""
    known = _catalog_accounts.get(provider_id)
    return known is None or account_id is None or known == account_id


def mark_subscription_catalog_stale(provider_id: str) -> None:
    _stale_catalogs.add(provider_id)


def subscription_catalog_stale(provider_id: str) -> bool:
    return provider_id in _stale_catalogs


def saved_models_proven_for(provider_id: str, account_id: str | None) -> bool:
    """With no local catalog, the record kept with the credentials is the only sign of a rebind."""
    if account_id is None:
        return True
    bundle = codex_auth.load_oauth_bundle(provider_id)
    return bool(bundle) and bundle.get("catalog_account_id") == account_id


def subscription_catalog_known(provider_id: str) -> bool:
    """With a catalog, a slug the plan lacks has truly gone, which retires the old account's selections."""
    return provider_id in _offered_models


def offered_subscription_model(provider_id: str, model_id: str) -> dict[str, Any] | None:
    """What the plan said about one slug, for models the static registry cannot describe."""
    return _offered_models.get(provider_id, {}).get(model_id)


def restore_subscription_catalog(
    provider_id: str, bundle: dict[str, Any] | None
) -> list[dict[str, Any]]:
    saved = (bundle or {}).get("plan_catalog")
    if (
        provider_id not in _offered_models
        and isinstance(saved, dict)
        and saved.get("account_id") == bundle.get("account_id")
    ):
        _offered_models[provider_id] = {model["id"]: model for model in saved["models"]}
        _catalog_accounts[provider_id] = saved["account_id"]
        _stale_catalogs.discard(provider_id)
    return list(_offered_models.get(provider_id, {}).values())


def forget_subscription_models(provider_id: str) -> None:
    # Dropping the ticket retires in-flight reads; the never-reissued serial stops a late one matching.
    _catalog_generations[provider_id] = _catalog_generations.get(provider_id, 0) + 1
    _catalog_requests.pop(provider_id, None)
    _models_cache.pop(provider_id, None)
    _offered_models.pop(provider_id, None)
    _catalog_accounts.pop(provider_id, None)
    _stale_catalogs.discard(provider_id)


def _subscription_headers(token: str, account: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {token}",
        "chatgpt-account-id": account,
        "originator": OPENAI_CODEX_ORIGINATOR,
        "User-Agent": OPENAI_CODEX_USER_AGENT,
        "Accept": "application/json",
    }


async def subscription_usage(provider_id: str) -> list[dict]:
    token, account = await codex_auth.resolve_access(provider_id)
    async with _create_http_client() as client:
        for attempt in range(2):
            response = await client.get(
                "https://chatgpt.com/backend-api/wham/usage",
                headers = _subscription_headers(token, account),
                timeout = 10,
            )
            if response.status_code != 401 or attempt:
                break
            token, account = await codex_auth.resolve_access(
                provider_id, force_refresh = True, expected_access_token = token
            )
        response.raise_for_status()
        limits = response.json().get("rate_limit")

    windows = []
    for key in ("primary_window", "secondary_window"):
        window = limits.get(key) if isinstance(limits, dict) else None
        if not isinstance(window, dict):
            continue
        used = window.get("used_percent")
        duration = window.get("limit_window_seconds")
        reset = window.get("reset_at")
        if type(used) not in (int, float) or not 0 <= used <= 100:
            continue
        windows.append(
            {
                "used_percent": used,
                "seconds": duration if type(duration) is int and duration > 0 else None,
                "reset_at": reset if type(reset) is int and 0 < reset < 10**11 else None,
            }
        )
    return windows


async def list_subscription_models(
    provider_id: str,
    access_token: str,
    account_id: str,
    force: bool = False,
) -> list[dict[str, Any]]:
    """Slugs the ChatGPT plan can reach (others 400 upstream); ``force`` bypasses the cache on reload."""
    if _catalog_accounts.get(provider_id) not in (None, account_id):
        # Reauthorizing as another account drops the old catalog; nothing else clears it on reconnect.
        forget_subscription_models(provider_id)
    if not force:
        cached = cached_subscription_models(provider_id)
        if cached is not None:
            return cached

    # Ticket taken after the lookup so a slow forced reload is not overtaken by a listing started meanwhile.
    generation = _catalog_generations.get(provider_id, 0)
    client_version = await codex_client_version(force = force)
    ticket = (
        _begin_catalog_request(provider_id)
        if _catalog_generations.get(provider_id, 0) == generation
        else None
    )
    url = _validated_models_url()

    client = _create_http_client()
    try:
        response = await client.get(
            url,
            headers = _subscription_headers(access_token, account_id),
            params = {"client_version": client_version},
        )
        if response.status_code == 401:
            # Upstream may reject a token before expiry; one forced refresh like the responses transport, else the editor cannot load a catalog.
            try:
                access_token, account_id = await codex_auth.resolve_access(
                    provider_id,
                    force_refresh = True,
                    expected_access_token = access_token,
                )
            except CodexReauthorizationRequired as exc:
                raise CodexReauthorizationError(
                    "ChatGPT authorization expired. Reconnect this connection.",
                    status = 401,
                ) from exc
            except Exception as exc:
                # Refresh failure is transient, not reauthorization: treating it as one sends the user to reconnect a connection whose credentials are probably fine.
                raise CodexTransportError("Could not refresh ChatGPT authorization.") from exc
            response = await client.get(
                url,
                headers = _subscription_headers(access_token, account_id),
                params = {"client_version": client_version},
            )
        if response.status_code == 401:
            # Record rejection against that token under the write guard, or a concurrent rotation is overwritten and auth_status keeps reporting connected.
            async with codex_auth.provider_oauth_write_guard(provider_id):
                codex_auth.mark_reauthorization_required(
                    provider_id, expected_access_token = access_token
                )
            raise CodexReauthorizationError(
                "ChatGPT authorization expired. Reconnect this connection.",
                status = 401,
            )
        if response.status_code != 200:
            detail = await _upstream_error_detail(response)
            suffix = f" {detail}" if detail else ""
            raise CodexTransportError(
                f"Could not list ChatGPT Codex models ({response.status_code}).{suffix}",
                status = response.status_code,
            )
        try:
            payload = response.json()
        except ValueError as exc:
            raise CodexTransportError("ChatGPT returned an unreadable model list.") from exc
    except httpx.HTTPError as exc:
        raise CodexTransportError("Could not reach ChatGPT Codex.") from exc
    finally:
        await client.aclose()

    raw = payload.get("models") if isinstance(payload, dict) else None
    models: list[dict[str, Any]] = []
    seen_slugs: set[str] = set()
    for item in raw or []:
        model = _normalize_subscription_model(item)
        if model is None:
            continue
        if model["id"] in seen_slugs:
            # Duplicate slug: first wins so the list and by-id map agree, else the picker offers a model that every send refuses.
            continue
        seen_slugs.add(model["id"])
        models.append(model)
    if not any(model.get("listed") for model in models):
        return models
    if ticket is None or _catalog_requests.get(provider_id) != ticket:
        # Overtaken: do not commit a catalog for a possibly rebound account.
        return models
    # that counter only sees this process, and rebinding travels through the installation DB
    current_bundle = codex_auth.load_oauth_bundle(provider_id)
    if current_bundle and current_bundle.get("account_id") != account_id:
        return models
    if len(_models_cache) >= _MODELS_CACHE_MAX_ENTRIES:
        # Only the TTL cache is cleared: dropping per-account evidence would license stale saved slugs; forget_subscription_models releases it.
        _models_cache.clear()
    _models_cache[provider_id] = (time.time() + _MODELS_CACHE_TTL_SECONDS, models)
    _offered_models[provider_id] = {model["id"]: model for model in models}
    _catalog_accounts[provider_id] = account_id
    _stale_catalogs.discard(provider_id)
    saved = {"account_id": account_id, "models": models}
    if current_bundle and current_bundle.get("plan_catalog") != saved:
        try:
            await codex_auth.remember_plan_catalog(provider_id, account_id, models)
        except Exception:
            # Held in memory either way; a busy credential guard must not fail the listing.
            pass
    return models


async def ensure_subscription_models(provider_id: str) -> set[str]:
    """Fetches slugs when this process holds none; unreachable upstream returns empty so callers keep to the saved models, not lock the account out."""
    listed = offered_subscription_model_ids(provider_id)
    if listed:
        return listed
    try:
        access_token, account_id = await codex_auth.resolve_access(provider_id)
        models = await list_subscription_models(provider_id, access_token, account_id)
    except (codex_auth.CodexAuthError, CodexReauthorizationError):
        # the connection needs reconnecting, a different answer from "this plan does not list that model"
        raise
    except Exception:
        return set()
    listed = offered_subscription_model_ids(provider_id)
    if listed:
        return listed
    # a read overtaken by a newer one still came from upstream for the account resolved above
    current_bundle = codex_auth.load_oauth_bundle(provider_id)
    if current_bundle and current_bundle.get("account_id") == account_id:
        return {model["id"] for model in models if model.get("listed")}
    return set()


def _retry_after_ms_seconds(response: httpx.Response) -> str | None:
    """``retry-after-ms`` as whole seconds. The client's own backoff already reads this header,
    so dropping it here left only it honoured and the caller's retry guessing."""
    raw = response.headers.get("retry-after-ms")
    if not raw:
        return None
    try:
        return str(max(0.0, float(raw) / 1000.0))
    except ValueError:
        return None


def _quota_metadata(response: httpx.Response, *, terminal: bool = False) -> dict[str, Any]:
    values = {
        "retry_after": response.headers.get("retry-after") or _retry_after_ms_seconds(response),
        "requests_reset": response.headers.get("x-ratelimit-reset-requests"),
        "tokens_reset": response.headers.get("x-ratelimit-reset-tokens"),
    }
    metadata = {key: value for key, value in values.items() if value}
    if terminal:
        # Exhausted, not throttled: mark terminal so clients do not wait out a 429.
        metadata["terminal"] = True
    return metadata


async def _upstream_error_detail(response: httpx.Response) -> str | None:
    """Extract only structured, bounded upstream error text; never echo HTML."""
    try:
        await response.aread()
        payload = response.json()
    except (ValueError, json.JSONDecodeError, httpx.HTTPError, AttributeError):
        return None
    error = payload.get("error") if isinstance(payload, dict) else None
    if isinstance(error, dict):
        message = error.get("message")
        code = error.get("code") or error.get("type")
        detail = message if isinstance(message, str) and message.strip() else code
    elif isinstance(error, str):
        detail = error
    else:
        # The subscription endpoint reports rejected models as a bare "detail".
        detail = payload.get("detail") if isinstance(payload, dict) else None
    if not isinstance(detail, str):
        return None
    return " ".join(detail.split())[:500] or None


async def _upstream_error_code(response: httpx.Response) -> str | None:
    """The structured error's code or type. _upstream_error_detail prefers the display message
    and drops these, which hides a terminal code behind a generic "slow down" sentence."""
    try:
        # Reads the body before parsing; a failed read raises StreamError, not HTTPError.
        await response.aread()
        payload = response.json()
    except (ValueError, json.JSONDecodeError, httpx.HTTPError, httpx.StreamError, AttributeError):
        return None
    error = payload.get("error") if isinstance(payload, dict) else None
    if not isinstance(error, dict):
        return None
    code = error.get("code") or error.get("type")
    return code if isinstance(code, str) and code.strip() else None


async def _wait_for_cancel(cancel_event: threading.Event) -> None:
    while not cancel_event.is_set():
        await asyncio.sleep(0.05)


@asynccontextmanager
async def _stream_response(
    client: httpx.AsyncClient,
    *,
    url: str,
    headers: dict[str, str],
    body: dict[str, Any],
    cancel_event: threading.Event | None,
):
    """Open a streaming response while allowing pre-header cancellation."""
    context = client.stream("POST", url, headers = headers, json = body)
    if cancel_event is None:
        async with context as response:
            yield response
        return
    if cancel_event.is_set():
        yield None
        return

    enter_task = asyncio.create_task(context.__aenter__())
    cancel_task = asyncio.create_task(_wait_for_cancel(cancel_event))
    done, _pending = await asyncio.wait(
        {enter_task, cancel_task}, return_when = asyncio.FIRST_COMPLETED
    )
    if cancel_task in done and cancel_event.is_set():
        enter_task.cancel()
        await asyncio.gather(enter_task, return_exceptions = True)
        yield None
        return

    cancel_task.cancel()
    await asyncio.gather(cancel_task, return_exceptions = True)
    response = await enter_task
    try:
        yield response
    finally:
        await context.__aexit__(None, None, None)


_RETRYABLE_STATUSES = frozenset({429, 500, 502, 503, 504})
_MAX_TRANSIENT_RETRIES = 2
_CONTINUE_PROMPT = (
    "Your previous reply was cut off. Continue it from exactly where it stopped, "
    "without repeating anything already written."
)


def _is_terminal_quota(detail: str | None) -> bool:
    if not detail:
        return False
    lowered = detail.lower()
    return any(
        marker in lowered
        for marker in (
            "usage limit",
            "insufficient_quota",
            "out of budget",
            "quota exceeded",
            "available balance",
            "billing",
        )
    )


def _retry_delay_seconds(response: httpx.Response, attempt: int) -> float:
    raw = response.headers.get("retry-after-ms")
    if raw:
        try:
            return min(60.0, max(0.0, float(raw) / 1000.0))
        except ValueError:
            pass
    raw = response.headers.get("retry-after")
    if raw:
        try:
            return min(60.0, max(0.0, float(raw)))
        except ValueError:
            pass
    return float(2**attempt)


async def _retry_pause(delay: float, cancel_event: threading.Event | None) -> None:
    deadline = asyncio.get_running_loop().time() + delay
    while True:
        if cancel_event is not None and cancel_event.is_set():
            return
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            return
        await asyncio.sleep(min(0.1, remaining))


@asynccontextmanager
async def _validated_stream_response(
    client: httpx.AsyncClient,
    *,
    url: str,
    headers: dict[str, str],
    body: dict[str, Any],
    cancel_event: threading.Event | None,
    refresh_access: Callable[[], Awaitable[tuple[str, str]]] | None,
):
    refreshed = False

    token = headers.get("Authorization", "").removeprefix("Bearer ")
    for attempt in range(_MAX_TRANSIENT_RETRIES + 1):
        yielded = False
        try:
            async with _stream_response(
                client,
                url = url,
                headers = headers,
                body = body,
                cancel_event = cancel_event,
            ) as response:
                if response is None:
                    yield None
                    return
                if 200 <= response.status_code < 300:
                    yielded = True
                    yield response
                    return
                if 300 <= response.status_code < 400:
                    raise CodexTransportError(
                        "ChatGPT Codex endpoint returned a forbidden redirect."
                    )
                detail = await _upstream_error_detail(response)
                if response.status_code == 401 and refresh_access is not None and not refreshed:
                    try:
                        token, account_id = await refresh_access()
                    except CodexReauthorizationRequired as exc:
                        raise CodexReauthorizationError(
                            "ChatGPT authorization expired. Reconnect this connection.",
                            status = 401,
                            metadata = {"access_token": token},
                        ) from exc
                    except Exception as exc:
                        raise CodexTransportError(
                            "Could not refresh ChatGPT authorization. Please retry.",
                            status = 502,
                        ) from exc
                    headers["Authorization"] = f"Bearer {token}"
                    headers["chatgpt-account-id"] = account_id
                    refreshed = True
                    continue
                if response.status_code == 401:
                    raise CodexReauthorizationError(
                        "ChatGPT authorization expired. Reconnect this connection.",
                        status = 401,
                        metadata = {"access_token": token},
                    )
                code = await _upstream_error_code(response)
                terminal_quota = _is_terminal_quota(detail) or _is_terminal_quota(code)
                retryable = response.status_code in _RETRYABLE_STATUSES and not terminal_quota
                if retryable and attempt < _MAX_TRANSIENT_RETRIES:
                    await _retry_pause(_retry_delay_seconds(response, attempt), cancel_event)
                    if cancel_event is not None and cancel_event.is_set():
                        yield None
                        return
                    continue
                if response.status_code == 429:
                    raise CodexQuotaError(
                        "ChatGPT subscription quota is temporarily unavailable.",
                        status = 429,
                        metadata = _quota_metadata(response, terminal = terminal_quota),
                    )
                # The retry checks the error text, but the display message can omit the code.
                if code == "context_length_exceeded" and detail and code not in detail:
                    detail = f"{code}: {detail}"
                suffix = f" {detail}" if detail else ""
                raise CodexTransportError(
                    f"ChatGPT Codex request failed ({response.status_code}).{suffix}",
                    status = response.status_code,
                )
        except httpx.HTTPError as exc:
            if yielded:
                raise
            if attempt >= _MAX_TRANSIENT_RETRIES:
                raise CodexTransportError("Could not reach ChatGPT Codex.") from exc
            await _retry_pause(float(2**attempt), cancel_event)
            if cancel_event is not None and cancel_event.is_set():
                yield None
                return
    raise CodexTransportError("Could not reach ChatGPT Codex.")


class OpenAICodexClient:
    def __init__(
        self,
        access_token: str,
        account_id: str,
        *,
        fast_mode: bool = False,
        refresh_access: Callable[[], Awaitable[tuple[str, str]]] | None = None,
    ) -> None:
        self._token, self._account_id = access_token, account_id
        self._fast_mode = fast_mode
        self._refresh_access = refresh_access
        self._client = _create_http_client()

    async def _refresh_credentials(self) -> tuple[str, str]:
        if self._refresh_access is None:
            raise CodexReauthorizationError(
                "ChatGPT authorization expired. Reconnect this connection.",
                status = 401,
            )
        token, account_id = await self._refresh_access()
        self._token, self._account_id = token, account_id
        return token, account_id

    async def close(self) -> None:
        self._token = ""
        await self._client.aclose()

    async def stream(
        self,
        *,
        provider_id: str,
        thread_id: str | None,
        messages: list[dict[str, Any]],
        model: str,
        max_tokens: int | None,
        reasoning_effort: str | None,
        tools: list[dict[str, Any]] | None,
        tool_choice: Any,
        response_format: dict[str, Any] | None = None,
        cancel_event: threading.Event | None = None,
        continue_final_message: bool = False,
    ) -> AsyncGenerator[str, None]:
        partial_tail = ""
        if continue_final_message and messages and messages[-1].get("role") == "assistant":
            # The Responses endpoint has no assistant prefill, so a resumed reply would start over.
            partial_tail = content_to_text(messages[-1].get("content"))[-1:]
            messages = [*messages, {"role": "user", "content": _CONTINUE_PROMPT}]
        instructions, input_items = _responses_input(messages)
        conversation_id = thread_id or secrets.token_urlsafe(24)
        affinity = hashlib.sha256(
            f"{provider_id}\0{self._account_id}\0{conversation_id}".encode()
        ).hexdigest()[:48]
        body: dict[str, Any] = {
            "model": model,
            "instructions": instructions,
            "input": input_items,
            "store": False,
            "stream": True,
            "text": {"verbosity": "low"},
            "include": ["reasoning.encrypted_content"],
            "prompt_cache_key": affinity,
            "tool_choice": "auto",
            "parallel_tool_calls": True,
        }
        response_type = response_format.get("type") if isinstance(response_format, dict) else None
        if response_type == "json_object":
            body["text"]["format"] = {"type": "json_object"}
        elif response_type == "json_schema":
            schema = response_format.get("json_schema")
            if isinstance(schema, dict) and isinstance(schema.get("schema"), dict):
                body["text"]["format"] = {
                    "type": "json_schema",
                    "name": str(schema.get("name") or "response"),
                    "schema": schema["schema"],
                    "strict": bool(schema.get("strict", True)),
                }
        # Codex Responses endpoint rejects max_output_tokens; do not forward a token cap.
        if self._fast_mode:
            body["service_tier"] = "priority"
        if reasoning_effort:
            body["reasoning"] = {"effort": reasoning_effort, "summary": "auto"}
        if tools:
            converted = []
            for tool in tools:
                function = (
                    tool.get("function")
                    if isinstance(tool, dict) and tool.get("type") == "function"
                    else None
                )
                if isinstance(function, dict) and function.get("name"):
                    converted.append(
                        {
                            "type": "function",
                            "name": function["name"],
                            "description": function.get("description", ""),
                            "parameters": normalize_function_schema(function.get("parameters")),
                        }
                    )
            if converted:
                body["tools"] = converted
        if isinstance(tool_choice, str) and tool_choice in ("auto", "none", "required"):
            body["tool_choice"] = tool_choice
        elif isinstance(tool_choice, dict):
            fn = tool_choice.get("function") or {}
            if fn.get("name"):
                body["tool_choice"] = {"type": "function", "name": fn["name"]}
        request_id = hashlib.sha256(f"{affinity}\0{time.time_ns()}".encode()).hexdigest()[:32]
        headers = {
            "Authorization": f"Bearer {self._token}",
            "chatgpt-account-id": self._account_id,
            "originator": OPENAI_CODEX_ORIGINATOR,
            "User-Agent": OPENAI_CODEX_USER_AGENT,
            "OpenAI-Beta": "responses=experimental",
            "Accept": "text/event-stream",
            "Content-Type": "application/json",
            "session-id": affinity,
            "x-client-request-id": request_id,
        }
        completion_id = f"chatcmpl-codex-{request_id}"
        emitted_terminal, saw_tool_call = False, False
        output_tokens = 0.0
        reasoning_items: list[dict[str, Any]] = []
        cancel_task: asyncio.Task | None = None
        try:
            async with _validated_stream_response(
                self._client,
                url = _validated_responses_url(),
                headers = headers,
                body = body,
                cancel_event = cancel_event,
                refresh_access = (
                    self._refresh_credentials if self._refresh_access is not None else None
                ),
            ) as response:
                if response is None:
                    return
                if cancel_event is not None:

                    async def _close_on_cancel() -> None:
                        await _wait_for_cancel(cancel_event)
                        await response.aclose()

                    cancel_task = asyncio.create_task(_close_on_cancel())
                event_name, tool_indexes = "", {}
                try:
                    async for line in aiter_sse_lines(response):
                        if cancel_event is not None and cancel_event.is_set():
                            return
                        if not line:
                            event_name = ""
                            continue
                        if line.startswith("event:"):
                            event_name = line[6:].strip()
                            continue
                        if not line.startswith("data:"):
                            continue
                        raw = line[5:].strip()
                        if raw == "[DONE]":
                            break
                        try:
                            event = json.loads(raw)
                            kind = response_event_type(event, event_name)
                        except (ValueError, json.JSONDecodeError) as exc:
                            raise CodexTransportError(
                                "ChatGPT returned a malformed stream."
                            ) from exc
                        if kind in ("response.created", "response.in_progress"):
                            continue
                        if kind in ("response.output_text.delta", "response.refusal.delta"):
                            delta = event.get("delta")
                            if not isinstance(delta, str):
                                raise CodexTransportError("ChatGPT returned a malformed stream.")
                            if partial_tail and delta:
                                if _needs_join_space(partial_tail, delta[0]):
                                    delta = " " + delta
                                partial_tail = ""
                            yield _chunk(completion_id, model, {"content": delta})
                            output_tokens += _estimated_tokens(delta)
                        elif kind in (
                            "response.reasoning_summary_text.delta",
                            "response.reasoning_text.delta",
                        ):
                            delta = event.get("delta")
                            if isinstance(delta, str):
                                yield _chunk(completion_id, model, {"reasoning_content": delta})
                                output_tokens += _estimated_tokens(delta)
                        elif kind == "response.output_item.added":
                            item = event.get("item")
                            if isinstance(item, dict) and item.get("type") == "function_call":
                                call_id, name = (
                                    item.get("call_id") or item.get("id"),
                                    item.get("name"),
                                )
                                if isinstance(call_id, str) and isinstance(name, str):
                                    saw_tool_call = True
                                    index = len(set(tool_indexes.values()))
                                    tool_indexes[call_id] = index
                                    if isinstance(item.get("id"), str):
                                        tool_indexes[item["id"]] = index
                                    yield _chunk(
                                        completion_id,
                                        model,
                                        {
                                            "tool_calls": [
                                                {
                                                    "index": index,
                                                    "id": call_id,
                                                    "type": "function",
                                                    "function": {"name": name, "arguments": ""},
                                                }
                                            ]
                                        },
                                    )
                        elif kind == "response.function_call_arguments.delta":
                            call_id, delta = (
                                event.get("call_id") or event.get("item_id"),
                                event.get("delta"),
                            )
                            if not isinstance(call_id, str) or not isinstance(delta, str):
                                raise CodexTransportError("ChatGPT returned a malformed stream.")
                            saw_tool_call = True
                            index = tool_indexes.setdefault(
                                call_id, len(set(tool_indexes.values()))
                            )
                            yield _chunk(
                                completion_id,
                                model,
                                {
                                    "tool_calls": [
                                        {"index": index, "function": {"arguments": delta}}
                                    ]
                                },
                            )
                        elif kind == "response.output_item.done":
                            item = event.get("item") or {}
                            if isinstance(item, dict) and item.get("type") == "function_call":
                                call_id = item.get("call_id") or item.get("id")
                                if (
                                    isinstance(call_id, str)
                                    and call_id not in tool_indexes
                                    and isinstance(item.get("name"), str)
                                ):
                                    saw_tool_call = True
                                    index = tool_indexes.setdefault(
                                        call_id, len(set(tool_indexes.values()))
                                    )
                                    yield _chunk(
                                        completion_id,
                                        model,
                                        {
                                            "tool_calls": [
                                                {
                                                    "index": index,
                                                    "id": call_id,
                                                    "type": "function",
                                                    "function": {
                                                        "name": item["name"],
                                                        "arguments": item.get("arguments", ""),
                                                    },
                                                }
                                            ]
                                        },
                                    )
                            elif (
                                isinstance(item, dict)
                                and item.get("type") == "reasoning"
                                and isinstance(item.get("encrypted_content"), str)
                            ):
                                reasoning_items.append(
                                    {
                                        "type": "reasoning",
                                        "id": item.get("id"),
                                        "encrypted_content": item["encrypted_content"],
                                        "summary": item.get("summary", []),
                                    }
                                )
                        elif kind in ("response.completed", "response.incomplete"):
                            response_body = event.get("response") or {}
                            delta: dict[str, Any] = {}
                            if reasoning_items:
                                delta["extra_content"] = {"openai_codex_reasoning": reasoning_items}
                            finish = (
                                "length"
                                if kind == "response.incomplete"
                                else ("tool_calls" if saw_tool_call else "stop")
                            )
                            yield _chunk(
                                completion_id,
                                model,
                                delta,
                                finish,
                                responses_usage_to_chat(response_body.get("usage")),
                            )
                            emitted_terminal = True
                            break
                        elif kind in ("response.failed", "error"):
                            error = (
                                event.get("error")
                                or (event.get("response") or {}).get("error")
                                or {}
                            )
                            code = error.get("code") if isinstance(error, dict) else None
                            raise CodexTransportError(
                                f"ChatGPT Codex generation failed{f' ({code})' if code else ''}."
                            )
                        if max_tokens is not None and output_tokens >= max_tokens:
                            yield _chunk(
                                completion_id,
                                model,
                                (
                                    {"extra_content": {"openai_codex_reasoning": reasoning_items}}
                                    if reasoning_items
                                    else {}
                                ),
                                "length",
                            )
                            emitted_terminal = True
                            break
                except httpx.HTTPError:
                    if cancel_event is not None and cancel_event.is_set():
                        return
                    raise
        finally:
            if cancel_task is not None:
                cancel_task.cancel()
        if not emitted_terminal and not (cancel_event is not None and cancel_event.is_set()):
            raise CodexTransportError("ChatGPT stream ended before completion.")
