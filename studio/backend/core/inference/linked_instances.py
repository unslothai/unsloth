# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import ipaddress
import json
import socket
import threading
import time
from typing import Optional
from urllib.parse import urlsplit

import httpx
from fastapi import HTTPException, Request
from fastapi.responses import Response, StreamingResponse

from core.inference import remote_unsloth
from core.inference.api_monitor import api_monitor
from core.inference.sse_control_frames import UI_EVENTS_HEADER
from loggers import get_logger
from hub.dependencies import HUB_HF_TOKEN_HEADER
from storage import linked_instances_db
from utils.account_context import current_account_id
from utils.current_date_prompt_settings import (
    CURRENT_DATE_TIMEZONE_HEADER,
    CURRENT_DATE_TIMEZONE_OFFSET_HEADER,
)

logger = get_logger(__name__)

MODEL_PREFIX = "@"
# Set on forwarded requests so a remote never forwards again (A links B links A).
HOP_HEADER = "X-Unsloth-Linked-Hop"
# Body `enable_tools: false` loses to a remote's `--enable-tools`; this header does not.
TOOLS_OFF_HEADER = "X-Unsloth-Linked-Tools-Off"
# Every request header that changes how a remote answers.
_FORWARDED_HEADERS = (
    "anthropic-version",
    "anthropic-beta",
    # Claude Code turns thinking off by omitting it, and only this may say it is Claude Code.
    "user-agent",
    # The caller's own, for a private model the remote downloads by request.
    HUB_HF_TOKEN_HEADER,
    CURRENT_DATE_TIMEZONE_HEADER,
    CURRENT_DATE_TIMEZONE_OFFSET_HEADER,
    "X-Unsloth-Require-Text",
)

_TOOL_FIELDS = (
    "enable_tools",
    "enabled_tools",
    "mcp_enabled",
    "deep_research_armed",
    "confirm_tool_calls",
    "bypass_permissions",
    "permission_mode",
)


def strip_tool_fields(body: dict, instance: dict) -> list[str]:
    if instance.get("allow_tools"):
        return []
    dropped = [f for f in _TOOL_FIELDS if body.get(f) not in (None, False)]
    for field in _TOOL_FIELDS:
        body.pop(field, None)
    # An explicit refusal, so a remote default cannot turn them back on.
    body["enable_tools"] = False
    return dropped


_CATALOG_TTL_S = 10.0
_PROBE_TIMEOUT = httpx.Timeout(20.0, connect = 5.0)

_catalog_cache: dict[str, tuple[float, list[dict]]] = {}
_http_client: Optional[httpx.AsyncClient] = None


def _client() -> httpx.AsyncClient:
    global _http_client
    if _http_client is None:
        _http_client = httpx.AsyncClient(trust_env = False)
    return _http_client


async def aclose() -> None:
    """At shutdown: pooled connections die with the event loop, and an embedded host may start another."""
    global _http_client
    client, _http_client = _http_client, None
    if client is not None:
        await client.aclose()


def _is_private_host(host: str) -> bool:
    if host.lower() == "localhost" or host.lower().endswith(".localhost"):
        return True
    try:
        infos = socket.getaddrinfo(host, None)
    except OSError:
        return False
    addresses = {ipaddress.ip_address(info[4][0].split("%")[0]) for info in infos}
    return bool(addresses) and all(a.is_private or a.is_loopback for a in addresses)


def normalize_base_url(base_url: str) -> str:
    from core.inference.providers import validate_provider_base_url

    url = validate_provider_base_url(base_url)
    if url.lower().endswith("/v1"):
        url = url[:-3].rstrip("/")
    parts = urlsplit(url)
    if parts.scheme == "http" and not _is_private_host(parts.hostname or ""):
        raise ValueError(
            "Use https for a public URL. Plain http is only allowed on this machine or your LAN."
        )
    return url


def split_model(model: object) -> Optional[tuple[str, str]]:
    if not isinstance(model, str) or not model.startswith(MODEL_PREFIX):
        return None
    name, _, remote = model[len(MODEL_PREFIX) :].partition("/")
    if not name or not remote:
        return None
    return name.lower(), remote


def _auth_headers(instance: dict) -> dict[str, str]:
    # DNS can move a plain http host off the LAN after saving; never send the key in clear then.
    parts = urlsplit(instance["base_url"])
    if parts.scheme == "http" and not _is_private_host(parts.hostname or ""):
        raise httpx.ConnectError(
            f"Linked instance '{instance.get('name')}' no longer resolves to this machine or "
            "your LAN; plain http to a public address is refused."
        )
    key = linked_instances_db.get_api_key(instance["id"])
    headers = {HOP_HEADER: "1"}
    if not instance.get("allow_tools"):
        headers[TOOLS_OFF_HEADER] = "1"
    if key:
        headers["Authorization"] = f"Bearer {key}"
    return headers


def _may_use_linked(request: Request) -> bool:
    from auth.authentication import request_admitted_without_credential
    from core.inference.load_policy import LoadPolicy, current_load_policy
    from hub.services.models import account_access

    if request.headers.get(HOP_HEADER):
        return False
    if account_access.managed_account():
        return False
    # An inference only key: the linked server would see the owner's key, model loads included.
    if current_load_policy() is LoadPolicy.NEVER:
        return False
    return not request_admitted_without_credential(request)


class LinkedToolsOffMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http" or not any(
            name.lower() == TOOLS_OFF_HEADER.lower().encode()
            for name, _ in scope.get("headers", ())
        ):
            await self.app(scope, receive, send)
            return
        from state.tool_policy import tools_force_disabled
        with tools_force_disabled():
            await self.app(scope, receive, send)


async def resolve(request: Request, model: object) -> Optional[tuple[dict, str]]:
    parts = split_model(model)
    if parts is None:
        return None
    name, remote_model = parts
    if not _may_use_linked(request):
        raise HTTPException(
            status_code = 403,
            detail = "Linked instances need the owner's full access API key as Authorization: Bearer, or a UI session. Keyless callers and inference only keys can't use them.",
        )
    instance = await asyncio.to_thread(linked_instances_db.get_instance_by_name, name)
    if instance is None:
        raise HTTPException(status_code = 404, detail = f"No linked instance named '{name}'.")
    return instance, remote_model


def _prompt_preview(body: dict) -> str:
    messages = body.get("messages")
    if isinstance(messages, list):
        for message in reversed(messages):
            if isinstance(message, dict) and message.get("role") == "user":
                content = message.get("content")
                if isinstance(content, str):
                    return content
                if isinstance(content, list):
                    return " ".join(
                        part.get("text", "")
                        for part in content
                        if isinstance(part, dict) and part.get("type") == "text"
                    )
    for key in ("prompt", "input"):
        if isinstance(body.get(key), str):
            return body[key]
    return ""


def _record_usage(entry_id: str, usage: object) -> None:
    if not isinstance(usage, dict):
        return
    if "cache_read_input_tokens" in usage or "cache_creation_input_tokens" in usage:
        # Anthropic counts cached input apart from input_tokens.
        api_monitor.set_usage(
            entry_id,
            uncached_prompt_tokens = usage.get("input_tokens"),
            cached_prompt_tokens = usage.get("cache_read_input_tokens"),
            cache_creation_prompt_tokens = usage.get("cache_creation_input_tokens"),
            completion_tokens = usage.get("output_tokens"),
        )
    else:
        api_monitor.set_usage(
            entry_id,
            prompt_tokens = usage.get("prompt_tokens", usage.get("input_tokens")),
            completion_tokens = usage.get("completion_tokens", usage.get("output_tokens")),
        )


def _record_json(entry_id: str, payload: object) -> None:
    if not isinstance(payload, dict):
        return
    text = ""
    choices = payload.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        text = (choices[0].get("message") or {}).get("content") or choices[0].get("text") or ""
    elif isinstance(payload.get("content"), list):
        text = "".join(b.get("text", "") for b in payload["content"] if isinstance(b, dict))
    elif isinstance(payload.get("output"), list):
        text = "".join(
            part.get("text", "")
            for item in payload["output"]
            if isinstance(item, dict) and item.get("type") == "message"
            for part in item.get("content") or ()
            if isinstance(part, dict) and part.get("type") == "output_text"
        )
    if isinstance(text, str):
        api_monitor.append_reply(entry_id, text, stamp_first_token = False)
    _record_usage(entry_id, payload.get("usage"))


_RESPONSES_REASONING_DELTAS = frozenset(
    {"response.reasoning_text.delta", "response.reasoning_summary_text.delta"}
)


def _record_sse_line(entry_id: str, line: str) -> Optional[dict]:
    if not line.startswith("data:"):
        return None
    try:
        event = json.loads(line[5:].strip())
    except ValueError:
        return None
    if not isinstance(event, dict):
        return None
    text = ""
    thinking = False
    choices = event.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        delta = choices[0].get("delta") or {}
        text = delta.get("content") or choices[0].get("text") or ""
        thinking = bool(delta.get("reasoning_content") or delta.get("reasoning"))
    elif event.get("type") == "content_block_delta":
        delta = event.get("delta") or {}
        text = delta.get("text") or ""
        thinking = bool(delta.get("thinking"))
    elif event.get("type") == "response.output_text.delta":
        text = event.get("delta") or ""
    elif event.get("type") in _RESPONSES_REASONING_DELTAS:
        thinking = bool(event.get("delta"))
    if isinstance(text, str) and text:
        api_monitor.append_reply(entry_id, text)
    elif thinking:
        api_monitor.mark_first_token(entry_id)
    _record_usage(
        entry_id,
        event.get("usage")
        or _dict(event.get("message")).get("usage")
        or _dict(event.get("response")).get("usage"),
    )
    return event


def _stream_error(event: Optional[dict]) -> Optional[str]:
    if not event:
        return None
    error = event.get("error")
    if event.get("type") == "response.failed":
        error = _dict(event.get("response")).get("error") or "response.failed"
    elif error is None and event.get("type") == "error":
        error = event.get("message") or "error"
    elif error is None:
        return None
    if isinstance(error, dict):
        return _text(error.get("message")) or "Error event from the linked instance"
    return _text(error) or "Error event from the linked instance"


class _RelayResponse(StreamingResponse):
    """Always releases the remote: a relay the client left before or between chunks runs no finally."""

    def __init__(self, *args, release, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._release = release

    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            await self._release()


_CUT_SHORT = "The linked instance stopped before finishing its reply."
_LAST_EVENTS = frozenset(
    {"message_stop", "error", "response.completed", "response.incomplete", "response.failed"}
)


def _ends_reply(line: str, event: Optional[dict]) -> bool:
    if event is None:
        return line.startswith("data:") and line[5:].strip() == "[DONE]"
    choices = event.get("choices")
    return (
        event.get("type") in _LAST_EVENTS
        or bool(event.get("error"))
        or (isinstance(choices, list) and any(_dict(c).get("finish_reason") for c in choices))
    )


def _cut_short_frame(path: str) -> bytes:
    error = {"message": _CUT_SHORT, "type": "upstream_error"}
    if path == "messages":
        body = {"type": "error", "error": {**error, "type": "api_error"}}
        return f"\n\nevent: error\ndata: {json.dumps(body)}\n\n".encode()
    if path == "responses":
        body = {"type": "error", "code": "upstream_error", "message": _CUT_SHORT}
        return f"\n\nevent: error\ndata: {json.dumps(body)}\n\n".encode()
    return f"\n\ndata: {json.dumps({'error': error})}\n\ndata: [DONE]\n\n".encode()


class _CallerGone(Exception):
    pass


async def _while_connected(request: Request, cancelled: threading.Event, waiting):
    """The remote may take minutes to load a model, and nothing cancels a handler whose caller left."""
    task = asyncio.ensure_future(waiting)
    try:
        while not (await asyncio.wait({task}, timeout = 0.5))[0]:
            if cancelled.is_set() or await request.is_disconnected():
                raise _CallerGone
        return task.result()
    finally:
        task.cancel()


async def _until_cancelled(chunks, cancelled: threading.Event):
    """Ends on a cancel even while the remote is silent, as it is during a long prompt or tool call."""
    step = None
    try:
        while not cancelled.is_set():
            step = asyncio.ensure_future(anext(chunks, None))
            while not (await asyncio.wait({step}, timeout = 0.25))[0]:
                if cancelled.is_set():
                    return
            if (chunk := step.result()) is None:
                return
            yield chunk
    finally:
        if step is not None and not step.done():
            step.cancel()
            await asyncio.wait({step})


def _reply_id(event: Optional[dict]) -> Optional[str]:
    """The id a caller may cancel by: a completion's, a message's or a response's."""
    event = event or {}
    reply = event.get("message") or event.get("response") or event
    value = reply.get("id") if isinstance(reply, dict) else None
    return value if isinstance(value, str) else None


class LinkedRun:
    """What `/cancel` reaches a forwarded request by. The route supplies the real registry."""

    def __init__(self) -> None:
        self.cancelled = threading.Event()

    def track(self, *keys) -> None:
        pass

    def close(self) -> None:
        pass


def _is_usage_only(event: Optional[dict]) -> bool:
    return bool(event) and event.get("choices") == [] and isinstance(event.get("usage"), dict)


async def forward(
    request: Request,
    path: str,
    target: tuple[dict, str],
    *,
    subject: Optional[str] = None,
    via_api_key: bool = False,
    body_overrides: Optional[dict] = None,
    run: Optional[LinkedRun] = None,
) -> Response:
    run = run or LinkedRun()
    instance, remote_model = target
    from core.inference.llama_keepwarm import (
        untrack_current_media_request,
        untrack_current_request,
    )

    untrack_current_request(request.scope)
    untrack_current_media_request(request.scope)
    body = await request.json()
    run.track(body.get("cancel_id"), body.get("session_id"))
    entry_id = api_monitor.start(
        endpoint = request.url.path,
        method = "POST",
        model = body.get("model") or "",
        prompt = _prompt_preview(body),
        subject = subject,
        via_api_key = via_api_key,
    )
    body["model"] = remote_model
    body.update(body_overrides or {})
    if dropped := strip_tool_fields(body, instance):
        logger.info(
            "linked_instance_tools_stripped",
            extra = {"instance": instance.get("name"), "fields": dropped},
        )
    stream = bool(body.get("stream"))
    strip_usage = False
    if stream and path in ("chat/completions", "completions"):
        options = body.get("stream_options")
        options = options if isinstance(options, dict) else {}
        if not options.get("include_usage"):
            body["stream_options"] = {**options, "include_usage": True}
            strip_usage = True
    try:
        headers = await asyncio.to_thread(_auth_headers, instance)
    except httpx.HTTPError as exc:
        api_monitor.fail(entry_id, str(exc))
        raise HTTPException(status_code = 502, detail = str(exc)) from exc
    account_id = current_account_id()
    session_id = body.get("session_id")
    if instance.get("allow_tools") and session_id and isinstance(session_id, str):
        # Files its tools write exist only there; the sandbox routes fetch them from this address.
        remote_unsloth.remember_session(session_id, account_id, instance["base_url"], headers)
    remote_auth = dict(headers)
    approvals: list[str] = []
    cancel_id = body.get("cancel_id")

    def remember_approval(approval_id: str) -> None:
        approvals.append(approval_id)
        remote_unsloth.remember_approval(approval_id, account_id, instance["base_url"], remote_auth)

    def stop_remote() -> None:
        # Closing the connection is not enough for a remote that is inside a tool call.
        if cancel_id and isinstance(cancel_id, str):
            remote_unsloth.cancel_remote_run_soon(
                _client(), instance["base_url"], remote_auth, cancel_id
            )

    if instance.get("allow_tools") and (value := request.headers.get(UI_EVENTS_HEADER)):
        # Without it the remote refuses to ask before a tool call.
        headers[UI_EVENTS_HEADER] = value
    for name in _FORWARDED_HEADERS:
        if value := request.headers.get(name):
            headers[name] = value

    client = _client()
    upstream_request = client.build_request(
        "POST",
        f"{instance['base_url']}/v1/{path}",
        json = body,
        headers = headers,
        timeout = httpx.Timeout(None if stream else 900.0, connect = 10.0),
    )
    try:
        upstream = await _while_connected(
            request, run.cancelled, client.send(upstream_request, stream = True)
        )
    except _CallerGone:
        stop_remote()
        api_monitor.finish(entry_id, "cancelled")
        return Response(status_code = 499)
    except httpx.HTTPError as exc:
        message = f"Linked instance '{instance['name']}' is unreachable ({type(exc).__name__})."
        api_monitor.fail(entry_id, message)
        raise HTTPException(status_code = 502, detail = message) from exc

    media_type = upstream.headers.get("content-type", "application/json")
    if not stream or upstream.status_code >= 400:
        try:
            content = await _while_connected(request, run.cancelled, upstream.aread())
        except _CallerGone:
            stop_remote()
            api_monitor.finish(entry_id, "cancelled")
            return Response(status_code = 499)
        except httpx.HTTPError as exc:
            message = (
                f"Linked instance '{instance['name']}' dropped the reply ({type(exc).__name__})."
            )
            api_monitor.fail(entry_id, message)
            raise HTTPException(status_code = 502, detail = message) from exc
        finally:
            await upstream.aclose()
        # A remote that is still downloading the model says when to ask again.
        retry_after = upstream.headers.get("retry-after")
        retry = {"Retry-After": retry_after} if retry_after else {}
        try:
            payload = json.loads(content)
        except ValueError:
            payload = None
        if upstream.status_code >= 400:
            error = payload.get("error") if isinstance(payload, dict) else None
            message = error.get("message") if isinstance(error, dict) else None
            api_monitor.fail(
                entry_id, message or f"HTTP {upstream.status_code} from '{instance['name']}'"
            )
        else:
            _record_json(entry_id, payload)
            api_monitor.finish(entry_id)
        if payload is None:
            return Response(
                content,
                status_code = upstream.status_code,
                media_type = relayed_media_type(media_type),
                headers = {**_RELAY_SAFETY_HEADERS, **retry, "Content-Disposition": "attachment"},
            )
        return Response(
            content,
            status_code = upstream.status_code,
            media_type = "application/json",
            headers = retry,
        )

    ended = path not in ("chat/completions", "completions", "responses", "messages")

    async def relay():
        nonlocal ended
        pending = b""
        error = None
        tracked = False
        try:
            async for chunk in _until_cancelled(upstream.aiter_bytes(), run.cancelled):
                *lines, pending = (pending + chunk).split(b"\n")
                out = []
                for line in lines:
                    text = line.decode("utf-8", errors = "replace").strip()
                    shown = remote_unsloth.relay_sse_line(text, remember_approval)
                    if shown != text:
                        line = shown.encode()
                    event = _record_sse_line(entry_id, text)
                    if not tracked and (reply_id := _reply_id(event)):
                        tracked = True
                        run.track(reply_id)
                    ended = ended or _ends_reply(text, event)
                    error = error or _stream_error(event)
                    if not (strip_usage and _is_usage_only(event)):
                        out.append(line + b"\n")
                if out:
                    yield b"".join(out)
            if pending:
                text = pending.decode("utf-8", errors = "replace").strip()
                event = _record_sse_line(entry_id, text)
                ended = ended or _ends_reply(text, event)
                error = error or _stream_error(event)
                yield pending
            if not ended and run.cancelled.is_set():
                if path in ("chat/completions", "completions"):
                    yield b"\n\ndata: [DONE]\n\n"
                return
            if not ended:
                error = _CUT_SHORT
                yield _cut_short_frame(path)
            if error:
                api_monitor.fail(entry_id, error)
            else:
                api_monitor.finish(entry_id)
        except Exception as exc:
            api_monitor.fail_open(
                entry_id, f"{type(exc).__name__} while streaming from '{instance['name']}'"
            )
            raise

    async def release():
        # No effect on a row the relay already closed.
        api_monitor.finish(entry_id, "cancelled")
        run.close()
        for approval_id in approvals:
            remote_unsloth.forget_approval(approval_id)
        if not ended:
            stop_remote()
        await upstream.aclose()

    return _RelayResponse(
        relay(),
        release = release,
        status_code = upstream.status_code,
        media_type = relayed_media_type(media_type),
        headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no", **_RELAY_SAFETY_HEADERS},
    )


FORWARDED_TASKS: frozenset[str] = frozenset({"text-to-image"})


async def fetch_models(instance: dict) -> list[dict]:
    headers = await asyncio.to_thread(_auth_headers, instance)
    response = await _client().get(
        f"{instance['base_url']}/v1/models", headers = headers, timeout = _PROBE_TIMEOUT
    )
    response.raise_for_status()
    payload = response.json()
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, list):
        raise ValueError("Unexpected /v1/models response")
    return [m for m in data if isinstance(m, dict) and isinstance(m.get("id"), str)]


async def probe(instance: dict) -> dict:
    started = time.monotonic()
    try:
        models = await fetch_models(instance)
    except httpx.HTTPStatusError as exc:
        code = exc.response.status_code
        error = (
            "The API key was rejected."
            if code in (401, 403)
            else f"The instance answered HTTP {code}."
        )
        return {"online": False, "error": error, "models": [], "latency_ms": None}
    except (httpx.HTTPError, ValueError):
        return {"online": False, "error": "Not reachable.", "models": [], "latency_ms": None}
    return {
        "online": True,
        "error": None,
        "models": [
            m
            for m in models
            if not m["id"].startswith(MODEL_PREFIX)
            and (
                m.get("task") is None
                or (isinstance(m["task"], str) and m["task"] in FORWARDED_TASKS)
            )
        ],
        "latency_ms": round((time.monotonic() - started) * 1000),
    }


async def _instance_catalog(instance: dict) -> list[dict]:
    cached = _catalog_cache.get(instance["id"])
    if cached and time.monotonic() - cached[0] < _CATALOG_TTL_S:
        return cached[1]
    result = await probe(instance)
    objects = [
        {
            # Speech routes run locally and never forward, so the row must not offer them.
            **{k: v for k, v in model.items() if not k.startswith("audio_")},
            "id": f"{MODEL_PREFIX}{instance['name']}/{model['id']}",
            "owned_by": instance["name"],
            "linked_instance": instance["name"],
        }
        for model in result["models"]
    ]
    _catalog_cache[instance["id"]] = (time.monotonic(), objects)
    return objects


async def catalog_objects(request: Optional[Request]) -> list[dict]:
    if request is None or not _may_use_linked(request):
        return []
    instances = await asyncio.to_thread(linked_instances_db.list_instances)
    results = await asyncio.gather(*(_instance_catalog(i) for i in instances))
    return [model for models in results for model in models]


def forget(instance_id: str) -> None:
    _catalog_cache.pop(instance_id, None)


_RELAYABLE_TYPES = (
    "image/",
    "video/",
    "audio/",
    "application/octet-stream",
    "text/event-stream",
)
_OPAQUE_TYPE = "application/octet-stream"
_RELAY_SAFETY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Content-Security-Policy": "default-src 'none'; img-src 'self' data: blob:; media-src 'self' data: blob:; sandbox",
    "X-Frame-Options": "DENY",
}


def relayed_media_type(upstream_type: str) -> str:
    base = (upstream_type or "").split(";")[0].strip().lower()
    return base if base.startswith(_RELAYABLE_TYPES) else _OPAQUE_TYPE


_INFO_PATHS = {
    "system": "/api/system",
    "hardware": "/api/system/hardware?include_details=true",
    "install": "/api/studio/install-source",
    "images": "/api/inference/images/status",
}


def _text(value: object, limit: int = 200) -> Optional[str]:
    return value[:limit] if isinstance(value, str) and value else None


def _number(value: object) -> Optional[float]:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _dict(value: object) -> dict:
    return value if isinstance(value, dict) else {}


async def _get_json(instance: dict, headers: dict, path: str) -> dict:
    response = await _client().get(
        f"{instance['base_url']}{path}", headers = headers, timeout = _PROBE_TIMEOUT
    )
    response.raise_for_status()
    return _dict(response.json())


def _gpus(system: dict, hardware: dict) -> list[dict]:
    devices = _dict(system.get("gpu")).get("devices")
    if isinstance(devices, list) and devices:
        return [
            {
                "name": _text(d.get("name")) or "GPU",
                "vram_total_gb": _number(d.get("memory_total_gb")),
                "vram_used_gb": _number(d.get("vram_used_gb")),
                "utilization_pct": _number(d.get("vram_utilization_pct")),
            }
            for d in devices[:16]
            if isinstance(d, dict)
        ]
    listed = hardware.get("gpus")
    if isinstance(listed, list):
        return [
            {
                "name": _text(g.get("name")) or "GPU",
                "vram_total_gb": _number(g.get("vram_total_gb")),
            }
            for g in listed[:16]
            if isinstance(g, dict)
        ]
    return []


async def fetch_info(instance: dict) -> dict:
    try:
        headers = await asyncio.to_thread(_auth_headers, instance)
    except httpx.HTTPError:
        return {"online": False, "error": "Not reachable."}
    keys = list(_INFO_PATHS)
    results = await asyncio.gather(
        *(_get_json(instance, headers, _INFO_PATHS[k]) for k in keys), return_exceptions = True
    )
    parts = {k: r for k, r in zip(keys, results) if isinstance(r, dict)}
    if not parts:
        first = results[0]
        if isinstance(first, httpx.HTTPStatusError) and first.response.status_code in (401, 403):
            error = "The API key was rejected."
        else:
            error = "Not reachable."
        return {"online": False, "error": error}
    system, hardware, install = (
        parts.get("system", {}),
        parts.get("hardware", {}),
        parts.get("install", {}),
    )
    images = parts.get("images", {})
    versions = _dict(hardware.get("versions"))
    packages = _dict(system.get("ml_packages"))
    memory, disk = _dict(system.get("memory")), _dict(system.get("disk"))
    return {
        "online": True,
        "error": None,
        "version": _text(install.get("current_version")) or _text(versions.get("unsloth")),
        "install_source": _text(install.get("install_source")),
        "update_available": install.get("update_available") is True,
        "latest_version": _text(install.get("latest_version")),
        "platform": _text(system.get("platform")),
        "python_version": _text(system.get("python_version")),
        "device_backend": _text(system.get("device_backend")),
        "torch": _text(versions.get("torch")) or _text(packages.get("torch")),
        "transformers": _text(versions.get("transformers")) or _text(packages.get("transformers")),
        "cuda": _text(versions.get("cuda")),
        "rocm": _text(versions.get("rocm")),
        "llama_cpp": _text(hardware.get("llama_cpp")),
        "gpus": _gpus(system, hardware),
        "cpu_count": _number(system.get("cpu_count")),
        "memory_total_gb": _number(memory.get("total_gb")),
        "memory_available_gb": _number(memory.get("available_gb")),
        "disk_total_gb": _number(disk.get("total_gb")),
        "disk_free_gb": _number(disk.get("free_gb")),
        "uptime_seconds": _number(system.get("uptime_seconds")),
        "image_model": _text(images.get("repo_id")) if images.get("loaded") is True else None,
    }
