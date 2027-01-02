# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import functools
import threading
from typing import Any, Optional

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from pydantic import Field

from auth.authentication import get_current_subject
from core.inference import key_models
from loggers import get_logger
from utils.lazy_model import BaseModel

logger = get_logger(__name__)

router = APIRouter()


# Bare paths only, so this cannot shadow /api/ or /v1/.
_ENGINE_PROBE_PATHS = frozenset(
    {
        "apply-template",
        "audio/transcriptions",
        "chat/completions",
        "chat/completions/input_tokens",
        "completion",
        "completions",
        "cors-proxy",
        "detokenize",
        "embedding",
        "embeddings",
        "health",
        "infill",
        "lora-adapters",
        "metrics",
        "models",
        "models/load",
        "models/sse",
        "models/unload",
        "rerank",
        "reranking",
        "responses",
        "responses/input_tokens",
        "slots",
        "tokenize",
        "tools",
    }
)

_ENGINE_PROBE_PREFIXES = ("slots/",)

# Slot save / restore stays denied: Studio owns slot persistence.
_PASSTHROUGH_ROUTES = frozenset(
    {
        ("GET", "metrics"),
        ("GET", "slots"),
        ("POST", "tokenize"),
        ("POST", "detokenize"),
    }
)
_PASSTHROUGH_TIMEOUT_S = 30.0

# Download, delete and /models/sse stay denied.
_MANAGEMENT_ROUTES = frozenset(
    {
        ("GET", "models"),
        ("POST", "models/load"),
        ("POST", "models/unload"),
    }
)
_SERVED_ROUTES = _PASSTHROUGH_ROUTES | _MANAGEMENT_ROUTES

_UNSERVED_V1_PROBE_PATHS = frozenset(
    {
        "v1/chat/completions/control",
        "v1/chat/completions/input_tokens",
        "v1/health",
        "v1/rerank",
        "v1/reranking",
        "v1/responses/input_tokens",
        "v1/stream",
        "v1/streams/lookup",
    }
)


def is_engine_probe_path(full_path: str) -> bool:
    normalized = full_path.strip("/").lower()
    return normalized in _ENGINE_PROBE_PATHS or normalized.startswith(_ENGINE_PROBE_PREFIXES)


def _inference():
    from routes import inference
    return inference


@functools.lru_cache(maxsize = 1)
def _studio_version() -> str:
    """Cached: the lookup runs git, which blocks the event loop."""
    try:
        from utils.studio_version import get_studio_version
        return get_studio_version()
    except Exception:  # noqa: BLE001 -- discovery must not 500 on a version lookup
        return "dev"


def _loaded_public_model_id() -> Optional[str]:
    inf = _inference()
    llama_backend = inf.get_llama_cpp_backend()
    if getattr(llama_backend, "is_loaded", False):
        return inf._llama_public_model_id(llama_backend)
    # peek, not get: the orchestrator's cold build waits on hardware detection.
    orchestrator = inf._peek_inference_backend()
    if orchestrator is not None and getattr(orchestrator, "active_model_name", None):
        return inf._orchestrator_public_model_id(orchestrator)
    return None


def _server_props() -> dict:
    """model_path is the public id: the absolute .gguf path must not reach the LAN."""
    llama_backend = _inference().get_llama_cpp_backend()
    public_id = _loaded_public_model_id()
    llama_loaded = bool(getattr(llama_backend, "is_loaded", False))
    props: dict[str, Any] = {}
    if llama_loaded:
        try:
            upstream = llama_backend._query_server_props()
        except Exception:  # noqa: BLE001
            upstream = None
        if isinstance(upstream, dict):
            props = dict(upstream)

    props.pop("model_path", None)
    if public_id:
        props["model_path"] = public_id

    for _child_only in ("ui", "ui_settings", "cors_proxy_enabled"):
        props.pop(_child_only, None)
    props["endpoint_props"] = False
    passthrough = llama_loaded and not _caller_is_managed_account()
    props["endpoint_slots"] = passthrough and props.get("endpoint_slots") is True
    props["endpoint_metrics"] = passthrough and props.get("endpoint_metrics") is True

    if llama_loaded:
        props.setdefault("default_generation_settings", {})
        settings = props["default_generation_settings"]
        if isinstance(settings, dict) and "n_ctx" not in settings:
            n_ctx = getattr(llama_backend, "context_length", None)
            if n_ctx:
                settings["n_ctx"] = int(n_ctx)
        if "total_slots" not in props:
            try:
                slots = int(getattr(llama_backend, "effective_parallel_slots", 0) or 0)
            except Exception:  # noqa: BLE001
                slots = 0
            if slots > 0:
                props["total_slots"] = slots
        props.setdefault("chat_template", getattr(llama_backend, "chat_template", "") or "")
    props["build_info"] = f"unsloth-studio/{_studio_version()}"
    return props


# Slash forms too: the catch-all would serve index.html for "/props/".
@router.get("/props", include_in_schema = False)
@router.get("/props/", include_in_schema = False)
@router.get("/v1/props", include_in_schema = False)
@router.get("/v1/props/", include_in_schema = False)
async def llama_props(current_subject: str = Depends(get_current_subject)):
    """llama-server-compatible ``GET /props``. The body reveals the resident model, so another account gets the same answer ``/api/inference/status`` gives it."""
    if await asyncio.to_thread(_resident_hidden_from_caller):
        from hub.services.models.account_access import hidden_resident_response
        return hidden_resident_response()
    name = None
    if key_models.limited():
        name = await asyncio.to_thread(_resident_name_for_key)
        if name is None:
            from hub.services.models.account_access import hidden_resident_response
            return hidden_resident_response()
    props = await asyncio.to_thread(_server_props)
    if name is not None:
        props.pop("model_alias", None)
        props["model_path"] = name
    return props


def _resident_hidden_from_caller() -> bool:
    from hub.services.models import account_access

    if not account_access.managed_account():
        return False
    if account_access.resident_hidden("chat"):
        return True
    try:
        slot = _inference()._loaded_slot_ident()
    except Exception:  # noqa: BLE001 - a backend that cannot say has nothing to hide
        return False
    return bool(slot) and account_access.resident_hidden("chat", slot)


def _resident_name_for_key() -> Optional[str]:
    llama = _inference().get_llama_cpp_backend()
    quant = getattr(llama, "hf_variant", None) if getattr(llama, "is_loaded", False) else None
    return key_models.resident_name(_loaded_public_model_id(), quant)


def _caller_is_managed_account() -> bool:
    from hub.services.models import account_access
    return account_access.managed_account()


def _upstream_client() -> httpx.AsyncClient:
    # verify=False: plain loopback HTTP, so skip loading the CA bundle.
    return httpx.AsyncClient(trust_env = False, verify = False)


def _engine_error(status_code: int, message: str) -> JSONResponse:
    if status_code == 400:
        error_type = "invalid_request_error"
    else:
        error_type = "unavailable_error" if status_code == 503 else "not_found_error"
    return JSONResponse(
        status_code = status_code,
        content = {"error": {"code": status_code, "message": message, "type": error_type}},
    )


async def _forward_to_llama_server(request: Request, path: str) -> Response:
    # Owner only: /slots and /metrics are server-wide.
    if await asyncio.to_thread(_caller_is_managed_account):
        return _engine_error(404, "API endpoint not found")
    # These requests name no model: they always reach the loaded one.
    if key_models.limited() and await asyncio.to_thread(_resident_name_for_key) is None:
        return _engine_error(503, "No model this API key may use is loaded")
    llama_backend = _inference().get_llama_cpp_backend()
    # Unload flips is_loaded before clearing _port, and port None raises InvalidURL.
    port = getattr(llama_backend, "_port", None)
    if not getattr(llama_backend, "is_loaded", False) or not port:
        mlx_backend = _inference()._active_mlx_backend() if path == "tokenize" else None
        if mlx_backend is not None:
            return await _mlx_tokenize(request, mlx_backend)
        return _engine_error(503, "No llama.cpp model is loaded")
    url = f"http://127.0.0.1:{port}/{path}"
    headers = dict(llama_backend._auth_headers or {})
    body = await request.body() if request.method == "POST" else None
    if body is not None:
        headers["Content-Type"] = request.headers.get("content-type", "application/json")
    try:
        async with _upstream_client() as client:
            upstream = await client.request(
                request.method,
                url,
                params = request.query_params,
                content = body,
                headers = headers,
                timeout = _PASSTHROUGH_TIMEOUT_S,
            )
    except httpx.HTTPError as exc:
        logger.info("llama-server passthrough %s /%s failed: %s", request.method, path, exc)
        return _engine_error(503, "llama.cpp server is not reachable")
    return Response(
        content = upstream.content,
        status_code = upstream.status_code,
        media_type = upstream.headers.get("content-type"),
    )


async def _mlx_tokenize(request: Request, backend) -> Response:
    try:
        body = await request.json()
    except ValueError:
        body = None
    content = body.get("content") if isinstance(body, dict) else None
    if not isinstance(content, (str, list)):
        return _engine_error(400, "'content' must be a string or an array")
    if body.get("with_pieces"):
        return _engine_error(400, "'with_pieces' is not supported for MLX models")
    # Refuse rather than ignore: specials are always parsed.
    if body.get("parse_special") is False:
        return _engine_error(400, "'parse_special': false is not supported for MLX models")

    add_special = body.get("add_special") is True
    pieces = [content] if isinstance(content, str) else list(content)

    # Without this event an abandoned request pins a worker thread.
    cancel = threading.Event()

    def tokenize():
        # A dummy leading id suppresses specials and is dropped afterwards.
        prompt = pieces if add_special else [0, *pieces]
        ids = backend.resolve_completion_prompt(prompt, cancel_event = cancel)["ids"]
        return ids if add_special else ids[1:]

    watcher = asyncio.create_task(_inference()._await_disconnect_then_cancel(request, cancel))
    try:
        tokens = await asyncio.to_thread(tokenize)
    except ValueError as exc:
        if any(piece != "" for piece in pieces):
            return _engine_error(400, str(exc))
        tokens = []
    except RuntimeError:
        return _engine_error(503, "No llama.cpp model is loaded")
    except InterruptedError:
        return _engine_error(499, "Request cancelled.")
    finally:
        await _inference()._stop_local_disconnect_cancel_watcher(watcher)
    return JSONResponse({"tokens": tokens})


def _make_passthrough(path: str):
    async def passthrough(request: Request, current_subject: str = Depends(get_current_subject)):
        return await _forward_to_llama_server(request, path)

    passthrough.__name__ = f"llama_passthrough_{path}"
    return passthrough


for _method, _path in sorted(_PASSTHROUGH_ROUTES):
    for _form in (f"/{_path}", f"/{_path}/"):
        router.add_api_route(
            _form,
            _make_passthrough(_path),
            methods = [_method],
            include_in_schema = False,
        )


@router.get("/version", include_in_schema = False)
@router.get("/version/", include_in_schema = False)
async def studio_version(current_subject: str = Depends(get_current_subject)):
    """Threaded like /props because the first call resolves the version."""
    return {"version": await asyncio.to_thread(_studio_version)}


class _ModelManageBody(BaseModel):
    model: str = Field(..., min_length = 1)


def _catalog_match(catalog: list[dict], model_id: str) -> Optional[tuple[str, dict, bool]]:
    wanted = model_id.strip()
    rows = {e["id"].lower(): e for e in catalog if isinstance(e.get("id"), str)}
    if wanted.lower() in rows:
        row = rows[wanted.lower()]
        return row["id"], row, False
    from core.inference.openai_auto_download import looks_like_quant

    from core.inference.local_model_resolver import local_gguf_pinned_variant

    base, sep, suffix = wanted.rpartition(":")
    # Only a quant or build key pins; any other suffix (":latest") means the bare repo.
    named = sep and (
        looks_like_quant(suffix) or local_gguf_pinned_variant(wanted, allow_scan = False) is not None
    )
    row = rows.get(base.strip().lower()) if named else None
    return (wanted, row, True) if row is not None else None


async def _chat_catalog(stale_ok: bool = False) -> list[dict]:
    rows = await _inference()._openai_catalog_objects(quant_pins = True, stale_ok = stale_ok)
    return [e for e in rows if e.get("task") is None]


async def _catalog_row(model_id: str) -> tuple[str, dict, bool]:
    # The caller's catalog, so managed accounts only reach models listed to them.
    catalog = await _chat_catalog()
    matched = _catalog_match(catalog, model_id)
    if matched is None and ":" in model_id:
        from core.inference.local_model_resolver import local_gguf_pinned_variant
        if await asyncio.to_thread(local_gguf_pinned_variant, model_id) is not None:
            matched = _catalog_match(catalog, model_id)
    if matched is None:
        raise HTTPException(status_code = 404, detail = "Model not found")
    return matched


async def _resolve_local(public_id: str) -> Optional[tuple]:
    from core.inference.local_model_resolver import (
        resolve_local_gguf,
        resolve_trusted_cached_local_gguf,
    )
    return resolve_trusted_cached_local_gguf(public_id) or await asyncio.to_thread(
        resolve_local_gguf, public_id
    )


def _same_path(a: Optional[str], b: Optional[str]) -> bool:
    import os
    return bool(a and b) and os.path.normpath(a) == os.path.normpath(b)


async def _unload_target(model_id: str, row: dict, pinned: bool) -> Optional[str]:
    from core.inference.openai_auto_download import looks_like_quant, split_model_ref

    # Naming another account's resident would reveal it.
    if not row.get("loaded") and await asyncio.to_thread(_resident_hidden_from_caller):
        return None
    inf = _inference()
    resolved = await _resolve_local(model_id)
    path = resolved[0] if resolved else None
    base, suffix = split_model_ref(model_id)
    from core.inference.local_model_resolver import (
        local_gguf_pinned_variant,
        local_gguf_same_build,
    )

    # not gated on suffix: split_model_ref cannot parse a directory-qualified build key
    wanted_variant = local_gguf_pinned_variant(model_id, allow_scan = False)
    if wanted_variant is None and suffix and looks_like_quant(suffix):
        wanted_variant = (resolved[1] if resolved else None) or suffix

    llama = inf.get_llama_cpp_backend()
    orchestrator = inf._peek_inference_backend()
    if getattr(llama, "is_loaded", False) or getattr(llama, "is_active", False):
        candidates = [(llama, llama.model_identifier, getattr(llama, "hf_variant", None))]
    else:
        # A switch keeps the old model active while the new one loads.
        loading = getattr(orchestrator, "get_loading_model", lambda: None)()
        active = getattr(orchestrator, "active_model_name", None)
        candidates = [(orchestrator, loading, None), (orchestrator, active, None)]
    for backend, running, running_variant in candidates:
        if not running:
            continue
        advertised = getattr(backend, "_openai_advertised_id", None)
        # Try the full id: an Ollama tag like "llama3:latest" is not a quant pin.
        named = _same_path(running, path) or any(
            advertised and name.strip().lower() == advertised.strip().lower()
            for name in (model_id, base)
        )
        if not named:
            continue
        if wanted_variant and not local_gguf_same_build(
            model_id.rpartition(":")[0], running_variant or "", wanted_variant
        ):
            continue
        return running
    filling = inf.model_slots.visible_loading()
    if filling and _same_path(filling[1], path):
        return path
    # A pin has no residency of its own; the base row's flag covers any resident quant.
    return model_id if row.get("loaded") and not pinned else None


async def _resolve_load_target(model_id: str):
    from core.inference.openai_auto_download import split_model_ref
    from core.inference.audio_cpp_models import asr_refusal
    from models.inference import LoadRequest

    public_id, _, pinned = await _catalog_row(model_id)
    refusal = await asyncio.to_thread(asr_refusal, public_id)
    if refusal:
        raise HTTPException(status_code = 400, detail = refusal)
    resolved = await _resolve_local(public_id)
    if resolved is None:
        if pinned:
            # No remote download from a catalog-gated route.
            raise HTTPException(status_code = 404, detail = "Model not found")
        # An NPU "lemonade:..." id is not a quant pin.
        return LoadRequest(model_path = public_id), public_id
    if resolved[1] and not pinned:
        from core.inference.llama_keepwarm import get_last_unloaded_model, loaded_identity
        current = get_last_unloaded_model() or loaded_identity()
        resolved = await asyncio.to_thread(
            _inference()._resolve_unnamed_quant, public_id, resolved, current
        )
    model_path, variant, loader_id = resolved[:3]
    request = LoadRequest(model_path = model_path, gguf_variant = variant)
    request._override_alias_id = request._advertised_id = loader_id or split_model_ref(public_id)[0]
    return await _inference()._with_saved_settings(request), public_id


async def _lifecycle_answer(work, model_id: str, *, label: str):
    from hub.services.models.account_access import gpu_busy_route

    async def _answer():
        await work
        return {"success": True, "model": model_id}

    @gpu_busy_route
    async def _padded():
        return await _inference()._tunnel_safe_json(_answer(), label = label)

    return await _padded()


# Outside /v1: Open WebUI strips it for management calls.
@router.get("/models", include_in_schema = False)
@router.get("/models/", include_in_schema = False)
async def manage_list_models(current_subject: str = Depends(get_current_subject)):
    return {"object": "list", "data": key_models.visible(await _chat_catalog(stale_ok = True))}


@router.post("/models/load", include_in_schema = False)
@router.post("/models/load/", include_in_schema = False)
async def manage_load_model(
    body: _ModelManageBody,
    fastapi_request: Request,
    current_subject: str = Depends(get_current_subject),
):
    request, public_id = await _resolve_load_target(body.model)
    work = _inference().load_model_gated(
        request, fastapi_request, current_subject, user_initiated = True
    )
    return await _lifecycle_answer(work, public_id, label = "Model load")


@router.post("/models/unload", include_in_schema = False)
@router.post("/models/unload/", include_in_schema = False)
async def manage_unload_model(
    body: _ModelManageBody, current_subject: str = Depends(get_current_subject)
):
    from models.inference import UnloadRequest

    model_id, row, pinned = await _catalog_row(body.model)
    if pinned and await _resolve_local(model_id) is None:
        raise HTTPException(status_code = 404, detail = "Model not found")
    target = await _unload_target(model_id, row, pinned)
    if target is None:
        return {"success": True, "model": model_id}
    request = UnloadRequest(model_path = target)
    work = _inference()._unload_model_impl(request, current_subject)
    return await _lifecycle_answer(work, model_id, label = "Model unload")


async def _probe_not_found():
    raise HTTPException(status_code = 404, detail = "API endpoint not found")


# Without these, POST gets 405; GET stays out so assets win.
_PROBE_DENIED_METHODS = ["HEAD", "POST", "PUT", "PATCH", "DELETE"]


# Both forms: no redirect rescues "POST /completion/".
def _both_forms(path: str) -> tuple:
    return (path, path + "/")


def _denied_methods(path: str) -> list:
    return [m for m in _PROBE_DENIED_METHODS if (m, path) not in _SERVED_ROUTES]


for _probe_path in sorted(_ENGINE_PROBE_PATHS):
    for _form in _both_forms(f"/{_probe_path}"):
        router.add_api_route(
            _form,
            _probe_not_found,
            methods = _denied_methods(_probe_path),
            include_in_schema = False,
        )

for _v1_path in sorted(_UNSERVED_V1_PROBE_PATHS):
    for _form in _both_forms(f"/{_v1_path}"):
        router.add_api_route(
            _form,
            _probe_not_found,
            methods = _PROBE_DENIED_METHODS,
            include_in_schema = False,
        )

for _slots_form in _both_forms("/slots/{id_slot}"):
    router.add_api_route(
        _slots_form,
        _probe_not_found,
        methods = _PROBE_DENIED_METHODS,
        include_in_schema = False,
    )


def add_get_denials(app) -> None:
    """API-only mode has no SPA catch-all, so these GETs would answer 405."""
    for path in sorted(_ENGINE_PROBE_PATHS) + sorted(_UNSERVED_V1_PROBE_PATHS):
        if ("GET", path) in _SERVED_ROUTES:
            continue
        for form in _both_forms(f"/{path}"):
            app.add_api_route(form, _probe_not_found, methods = ["GET"], include_in_schema = False)
    for form in _both_forms("/slots/{id_slot}"):
        app.add_api_route(form, _probe_not_found, methods = ["GET"], include_in_schema = False)
