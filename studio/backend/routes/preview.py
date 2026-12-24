# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Per-checkpoint preview endpoints: /p/{run}[/{checkpoint}]/v1/..."""

from __future__ import annotations

import asyncio
import html
from pathlib import Path
from urllib.parse import quote

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from loggers import get_logger

from auth.authentication import authenticated_without_credential, get_current_subject
from auth.storage import DEFAULT_ADMIN_USERNAME
from core.inference import linked_instances
from models.inference import ChatCompletionRequest, LoadRequest
from routes.inference import (
    _reject_unsupported_content_parts,
    _request_has_video,
    disable_openai_auto_switch_for_request,
    load_model_for_preview,
    openai_chat_completions,
)
from state.tool_policy import tools_force_disabled
from utils.client_ip import client_ip
from utils.models.checkpoints import list_preview_targets, resolve_preview_checkpoint
from utils.preview_rate_limit import check_rate_limit
from utils.preview_sharing_settings import get_preview_sharing_enabled
from utils.account_context import bind_account, reset_account
from utils.preview_token import preview_token_account, sign_preview_ref

logger = get_logger(__name__)

router = APIRouter()

# Public bearer link: cap generation so one call cannot hold the serialized GPU.
_PREVIEW_MAX_OUTPUT_TOKENS = 1024

# One model loads at a time, so serialize load+generate.
_preview_lock = asyncio.Lock()


def _extract_token(request: Request) -> str | None:
    token = request.query_params.get("k")
    if token:
        return token
    header = request.headers.get("authorization", "")
    if header[:7].lower() == "bearer ":
        return header[7:].strip() or None
    return None


def _verify_or_404(run: str, checkpoint: str | None, request: Request):
    """The account the capability opens, or 404. Never says which check failed."""
    ref = run if not checkpoint else f"{run}/{checkpoint}"
    account = preview_token_account(ref, _extract_token(request))
    if account is None:
        raise HTTPException(status_code = 404, detail = "Not found")
    if not get_preview_sharing_enabled():
        raise HTTPException(status_code = 404, detail = "Not found")
    return account


# The public routes carry no credential, so the capability decides whose outputs the ref resolves in.
async def _latest_account(run: str, request: Request):
    account = _verify_or_404(run, None, request)
    token = bind_account(account)
    try:
        yield account
    finally:
        reset_account(token)


async def _checkpoint_account(run: str, checkpoint: str, request: Request):
    account = _verify_or_404(run, checkpoint, request)
    token = bind_account(account)
    try:
        yield account
    finally:
        reset_account(token)


def _enforce_rate_limit(request: Request) -> None:
    retry_after = check_rate_limit(client_ip(request))
    if retry_after:
        raise HTTPException(
            status_code = 429,
            detail = "Too many preview requests. Please slow down.",
            headers = {"Retry-After": str(retry_after)},
        )


def _resolve_or_4xx(run: str, checkpoint: str | None):
    try:
        return resolve_preview_checkpoint(run, checkpoint)
    except ValueError as exc:
        # Detail can carry the absolute install path; never return it on this public route.
        logger.warning("preview path rejected: %s", exc)
        raise HTTPException(status_code = 400, detail = "Invalid run or checkpoint")
    except FileNotFoundError as exc:
        raise HTTPException(status_code = 404, detail = str(exc))


def _sanitize_preview_payload(
    payload: ChatCompletionRequest, is_lora: bool
) -> ChatCompletionRequest:
    requested = (
        payload.max_completion_tokens
        if payload.max_completion_tokens is not None
        else payload.max_tokens
    )
    capped_max_tokens = (
        min(requested, _PREVIEW_MAX_OUTPUT_TOKENS)
        if requested is not None
        else _PREVIEW_MAX_OUTPUT_TOKENS
    )
    return payload.model_copy(
        update = {
            "tools": None,
            "enable_tools": False,
            "enabled_tools": None,
            "mcp_enabled": False,
            "bypass_permissions": False,
            "confirm_tool_calls": False,
            "session_id": None,
            # A streamed body outlives tools_force_disabled(), so no thread archive may be reachable.
            "thread_id": None,
            "rag_scope": None,
            "openai_code_exec_container_id": None,
            "anthropic_code_exec_container_id": None,
            "provider_id": None,
            "provider_type": None,
            "external_model": None,
            "encrypted_api_key": None,
            "provider_base_url": None,
            "enable_thinking": False,
            "reasoning_effort": "none",
            "preserve_thinking": False,
            "use_adapter": True if is_lora else None,
            "max_tokens": capped_max_tokens,
            "max_completion_tokens": capped_max_tokens,
            "n": 1,
        }
    )


async def _unlock_after(body_iterator):
    try:
        async for chunk in body_iterator:
            yield chunk
    finally:
        _preview_lock.release()


async def _serve_chat(
    run: str, checkpoint: str | None, payload: ChatCompletionRequest, request: Request
):
    path = _resolve_or_4xx(run, checkpoint)
    _reject_unsupported_content_parts(payload)
    # A checkpoint cannot read a clip: refuse before the load the refusal would otherwise follow.
    if _request_has_video(payload):
        raise HTTPException(
            status_code = 400,
            detail = "Video input is only supported on a local GGUF model with video support.",
        )
    is_lora = (path / "adapter_config.json").exists()
    payload = _sanitize_preview_payload(payload, is_lora)
    # Public preview links always serve the selected checkpoint.
    if isinstance(payload.model, str) and payload.model.startswith(
        ("external::", "connection::", linked_instances.MODEL_PREFIX)
    ):
        payload = payload.model_copy(
            update = {"model": run if not checkpoint else f"{run}/{checkpoint}"}
        )
    scope = getattr(request, "scope", None)
    disable_openai_auto_switch_for_request(scope)
    from core.inference.llama_keepwarm import (
        begin_preview_serializer_wait,
        cancel_preview_serializer_wait,
        resume_preview_after_serializer,
    )

    serializer_waiting = begin_preview_serializer_wait(scope)
    keep_locked = False
    locked = False
    try:
        await _preview_lock.acquire()
        locked = True
        if serializer_waiting:
            await resume_preview_after_serializer(scope)
            serializer_waiting = False
        # Not the /load route: it returns while still loading, so chat would hit the old model.
        await load_model_for_preview(
            LoadRequest(model_path = str(path)), request, DEFAULT_ADMIN_USERNAME
        )
        with tools_force_disabled():
            response = await openai_chat_completions(payload, request, DEFAULT_ADMIN_USERNAME)
        if isinstance(response, StreamingResponse):
            response.body_iterator = _unlock_after(response.body_iterator)
            keep_locked = True
        return response
    finally:
        if serializer_waiting:
            cancel_preview_serializer_wait(scope)
        if not keep_locked and locked:
            _preview_lock.release()


@router.get("")
async def list_previews(
    request: Request,
    current_subject: str = Depends(get_current_subject),
    no_credential: bool = Depends(authenticated_without_credential),
):
    base = str(request.base_url)
    sharing_on = get_preview_sharing_enabled() and not no_credential
    previews = []
    for target in await asyncio.to_thread(list_preview_targets):
        ref = quote(target["ref"], safe = "/")
        token = sign_preview_ref(target["ref"]) if sharing_on else None
        previews.append(
            {
                **target,
                "url": f"{base}p/{ref}/v1",
                "key": token,
                "share_url": f"{base}p/{ref}?k={token}" if token else None,
            }
        )
    return {"object": "list", "data": previews, "sharing_enabled": sharing_on}


@router.post("/{run}/v1/chat/completions", dependencies = [Depends(_latest_account)])
async def preview_chat_latest(run: str, payload: ChatCompletionRequest, request: Request):
    _enforce_rate_limit(request)
    return await _serve_chat(run, None, payload, request)


@router.post("/{run}/{checkpoint}/v1/chat/completions", dependencies = [Depends(_checkpoint_account)])
async def preview_chat_checkpoint(
    run: str, checkpoint: str, payload: ChatCompletionRequest, request: Request
):
    _enforce_rate_limit(request)
    return await _serve_chat(run, checkpoint, payload, request)


def _models_response(run: str, checkpoint: str | None):
    path = _resolve_or_4xx(run, checkpoint)
    model_id = run if not checkpoint else f"{run}/{checkpoint}"
    return {
        "object": "list",
        "data": [
            {
                "id": model_id,
                "object": "model",
                "created": int(path.stat().st_mtime),
                "owned_by": "unsloth-studio",
            }
        ],
    }


# GET routes only stat the checkpoint dir (no GPU), so they are token-gated but not rate-limited.
@router.get("/{run}/v1/models", dependencies = [Depends(_latest_account)])
async def preview_models_latest(run: str, request: Request):
    return _models_response(run, None)


@router.get("/{run}/{checkpoint}/v1/models", dependencies = [Depends(_checkpoint_account)])
async def preview_models_checkpoint(run: str, checkpoint: str, request: Request):
    return _models_response(run, checkpoint)


# Serve logo/fonts here too: the SPA static mount is absent in --api-only (Tauri).
_FRONTEND_DIST = (Path(__file__).resolve().parents[2] / "frontend" / "dist").resolve()
_PREVIEW_ASSET_MEDIA_TYPES = {
    ".png": "image/png",
    ".woff": "font/woff",
    ".woff2": "font/woff2",
}


@router.get("/_assets/{asset_path:path}")
async def preview_asset(asset_path: str):
    from utils.datasets.remote_images import is_network_share

    joined = _FRONTEND_DIST / asset_path
    # Unauthenticated: resolve() on a share path makes Windows sign in to that host (NTLM).
    if is_network_share(asset_path) or is_network_share(str(joined)):
        raise HTTPException(status_code = 404, detail = "Not found")
    target = joined.resolve()
    media_type = _PREVIEW_ASSET_MEDIA_TYPES.get(target.suffix.lower())
    if media_type is None or not target.is_relative_to(_FRONTEND_DIST) or not target.is_file():
        raise HTTPException(status_code = 404, detail = "Not found")
    return FileResponse(target, media_type = media_type)


# Self-contained public page; only the title is interpolated.
_PREVIEW_PAGE_HTML = (
    Path(__file__).resolve().parent.parent / "assets" / "preview_page.html"
).read_text(encoding = "utf-8")

_PREVIEW_PAGE_CSP = (
    "default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
    "img-src 'self'; font-src 'self'; connect-src 'self'; base-uri 'none'"
)


def _preview_page(run: str, checkpoint: str | None) -> HTMLResponse:
    _resolve_or_4xx(run, checkpoint)
    title = run if not checkpoint else f"{run}/{checkpoint}"
    page = _PREVIEW_PAGE_HTML.replace("__TITLE__", html.escape(title))
    # no-referrer: the capability token rides in the query string, so keep it out of Referer headers.
    return HTMLResponse(
        page,
        headers = {
            "Content-Security-Policy": _PREVIEW_PAGE_CSP,
            "Referrer-Policy": "no-referrer",
        },
    )


@router.get("/{run}", response_class = HTMLResponse, dependencies = [Depends(_latest_account)])
async def preview_page_latest(run: str, request: Request):
    return _preview_page(run, None)


@router.get(
    "/{run}/{checkpoint}", response_class = HTMLResponse, dependencies = [Depends(_checkpoint_account)]
)
async def preview_page_checkpoint(run: str, checkpoint: str, request: Request):
    return _preview_page(run, checkpoint)
