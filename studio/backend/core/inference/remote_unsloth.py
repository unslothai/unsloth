# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Remote Unsloth connections: chats whose tools run on the remote instance (unslothai/unsloth#20442).

A peer advertising ``tools`` on ``/v1/unsloth/capabilities`` gets the request with
``enable_tools`` intact; its control frames are relayed so its tool cards render here.
"""

from __future__ import annotations

import hashlib
import json
import time
from typing import Any, AsyncIterator, Callable, Optional

import httpx

from core.inference.external_provider import _native_server_path
from core.inference.http_stream import aiter_sse_lines

REMOTE_UNSLOTH_PROVIDER_TYPE = "unsloth_studio"
PROTOCOL_VERSION = 1
CAPABILITIES_PATH = "/v1/unsloth/capabilities"
HANDSHAKE_OBJECT = "unsloth.instance.capabilities"

_PROBE_TTL_S = 60.0
_PROBE_TIMEOUT = httpx.Timeout(5.0, connect = 5.0)
# A chat must not wait on a handshake for its speed numbers: no figures is the fallback, not a slow reply.
_UI_PROBE_TIMEOUT = httpx.Timeout(2.0, connect = 2.0)
_probe_cache: dict[tuple[str, str], tuple[float, bool]] = {}
_ui_probe_cache: dict[tuple[str, str], tuple[float, bool]] = {}

# Routing, credentials and ids that only mean something on this instance.
_LOCAL_ONLY_FIELDS = frozenset(
    {
        "provider_id",
        "provider_type",
        "provider_api_type",
        "provider_base_url",
        "provider_reasoning_config",
        "encrypted_api_key",
        "extra_headers",
        "external_model",
        "sandbox_attachments",
        "rag_scope",
        "use_adapter",
        "image_generator",
        "run_tools_locally",
    }
)

# Browser and computer tools act on this machine's UI, which the remote cannot reach.
_LOCAL_UI_TOOL_NAMES = frozenset({"computer"})


def handshake_url(base_url: str) -> str:
    return _native_server_path(base_url, CAPABILITIES_PATH)


async def remote_reports_generation(http: httpx.AsyncClient, base_url: str, headers: dict) -> bool:
    """Whether this endpoint is a peer Studio that can report its own prompt and reply figures.

    Cached per (base URL, credential) like the tools probe, but its own cache and a tighter timeout: a
    peer that is slow to answer here costs the live figures, never the chat, and the tools decision keeps
    its own proven verdict."""
    key = (
        base_url,
        hashlib.sha256(json.dumps(sorted(headers.items())).encode("utf-8")).hexdigest(),
    )
    now = time.monotonic()
    cached = _ui_probe_cache.get(key)
    if cached is not None and now - cached[0] < _PROBE_TTL_S:
        return cached[1]
    is_peer = False
    try:
        response = await http.get(
            handshake_url(base_url),
            headers = headers,
            timeout = _UI_PROBE_TIMEOUT,
            follow_redirects = False,
        )
        is_peer = response.status_code == 200 and handshake_is_peer(response.json())
    except Exception:
        pass
    for stale in [k for k, (at, _) in _ui_probe_cache.items() if now - at >= _PROBE_TTL_S]:
        _ui_probe_cache.pop(stale, None)
    _ui_probe_cache[key] = (now, is_peer)
    return is_peer


def chat_url(base_url: str) -> str:
    return _native_server_path(base_url, "/v1/chat/completions")


def build_handshake(*, studio_version: str, tools: bool) -> dict[str, Any]:
    return {
        "object": HANDSHAKE_OBJECT,
        "protocol_version": PROTOCOL_VERSION,
        "studio_version": studio_version,
        "capabilities": {"tools": bool(tools)},
    }


def handshake_is_peer(body: Any) -> bool:
    """A versioned capabilities object from an Unsloth Studio or Desktop, whatever it can do.

    The only proof an endpoint is a peer rather than some server that happens to speak OpenAI, so it also
    gates being believed about one's own prompt and reply speed."""
    if not isinstance(body, dict) or body.get("object") != HANDSHAKE_OBJECT:
        return False
    version = body.get("protocol_version")
    return not isinstance(version, bool) and isinstance(version, int) and version >= 1


def handshake_runs_tools(body: Any) -> bool:
    """Only an explicit ``tools: true`` from a versioned handshake counts."""
    if not handshake_is_peer(body):
        return False
    capabilities = body.get("capabilities")
    return isinstance(capabilities, dict) and capabilities.get("tools") is True


async def remote_runs_tools(http: httpx.AsyncClient, base_url: str, headers: dict) -> bool:
    """Cached per (base URL, credential); any failure means this instance keeps running tools."""
    credential = hashlib.sha256(json.dumps(sorted(headers.items())).encode("utf-8")).hexdigest()
    key = (base_url, credential)
    now = time.monotonic()
    cached = _probe_cache.get(key)
    if cached is not None and now - cached[0] < _PROBE_TTL_S:
        return cached[1]
    try:
        response = await http.get(
            handshake_url(base_url),
            headers = headers,
            timeout = _PROBE_TIMEOUT,
            follow_redirects = False,
        )
        runs = response.status_code == 200 and handshake_runs_tools(response.json())
    except Exception:
        runs = False
    for stale in [k for k, (at, _) in _probe_cache.items() if now - at >= _PROBE_TTL_S]:
        _probe_cache.pop(stale, None)
    _probe_cache[key] = (now, runs)
    return runs


def _local_ui_tool_names() -> frozenset:
    from core.inference.browser_agent import BROWSER_TOOL_NAMES
    return _LOCAL_UI_TOOL_NAMES | BROWSER_TOOL_NAMES


def relay_body(payload: Any, model: str) -> dict[str, Any]:
    body = payload.model_dump(mode = "json", exclude_none = True)
    body = {k: v for k, v in body.items() if not k.startswith("_") and k not in _LOCAL_ONLY_FIELDS}
    body["model"] = model
    enabled = body.get("enabled_tools")
    if isinstance(enabled, list):
        local_ui = _local_ui_tool_names()
        body["enabled_tools"] = [name for name in enabled if name not in local_ui]
    return body


def relay_sse_line(line: str, on_approval: Callable[[str], None]) -> str:
    """Records approvals the remote parks and drops browser actions aimed at this machine's UI."""
    if not line.startswith("data:"):
        return line
    raw = line[5:].strip()
    if not raw.startswith("{"):
        return line
    try:
        payload = json.loads(raw)
    except ValueError:
        return line
    if not isinstance(payload, dict):
        return line
    approval_id = payload.get("approval_id")
    if payload.get("type") == "tool_start" and isinstance(approval_id, str) and approval_id:
        on_approval(approval_id)
    if "browser_action" not in payload:
        return line
    payload.pop("browser_action")
    return "data: " + json.dumps(payload, separators = (",", ":"))


class RemoteUnslothError(RuntimeError):
    pass


def _error_message(status_code: int, text: str) -> str:
    try:
        body = json.loads(text)
    except ValueError:
        body = None
    detail = None
    if isinstance(body, dict):
        error = body.get("error")
        detail = error.get("message") if isinstance(error, dict) else body.get("detail")
    if not isinstance(detail, str) or not detail.strip():
        detail = text.strip()[:300] or f"HTTP {status_code}"
    return f"Remote Unsloth returned {status_code}: {detail}"


async def stream_remote_chat(
    http: httpx.AsyncClient, base_url: str, headers: dict, body: dict, timeout: httpx.Timeout
) -> AsyncIterator[str]:
    """Yields the remote's SSE data and comment lines unchanged."""
    async with http.stream(
        "POST",
        chat_url(base_url),
        headers = {**headers, "Accept": "text/event-stream"},
        json = body,
        timeout = timeout,
        follow_redirects = False,
    ) as response:
        if response.status_code != 200:
            text = (await response.aread()).decode("utf-8", "replace")
            raise RemoteUnslothError(_error_message(response.status_code, text))
        # Comment lines carry the tool heartbeats that keep a durable run's lease alive.
        async for line in aiter_sse_lines(response):
            if line.startswith(("data:", ":")):
                yield line


# approval_id -> (account, base URL, headers): Approve/Deny in this UI is answered by the remote.
_pending_approvals: dict[str, tuple[str, str, dict]] = {}


def remember_approval(approval_id: str, account_id: str, base_url: str, headers: dict) -> None:
    _pending_approvals[approval_id] = (account_id, base_url, dict(headers))


def forget_approval(approval_id: str) -> None:
    _pending_approvals.pop(approval_id, None)


async def forward_approval_call(
    http: httpx.AsyncClient, approval_id: Optional[str], account_id: str, path: str, body: dict
) -> Optional[tuple[int, Any]]:
    """``None`` when the approval is not a remote one this account started."""
    target = _pending_approvals.get(approval_id or "")
    if target is None or target[0] != account_id:
        return None
    _, base_url, headers = target
    response = await http.post(
        _native_server_path(base_url, path),
        headers = headers,
        json = body,
        timeout = _PROBE_TIMEOUT,
        follow_redirects = False,
    )
    try:
        content = response.json()
    except ValueError:
        content = {"detail": response.text[:300]}
    return response.status_code, content
