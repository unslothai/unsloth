# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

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
# Past the peer's own 20 s deadline for fetching a cold thumbnail from the web.
_THUMBNAIL_TIMEOUT = httpx.Timeout(30.0, connect = 5.0)
_probe_cache: dict[tuple[str, str], tuple[float, bool]] = {}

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

_LOCAL_UI_TOOL_NAMES = frozenset({"computer"})


def handshake_url(base_url: str) -> str:
    return _native_server_path(base_url, CAPABILITIES_PATH)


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
    """Proves an Unsloth peer rather than any OpenAI-compatible server, whatever its tools flag says."""
    if not isinstance(body, dict) or body.get("object") != HANDSHAKE_OBJECT:
        return False
    version = body.get("protocol_version")
    return not isinstance(version, bool) and isinstance(version, int) and version >= 1


def handshake_runs_tools(body: Any) -> bool:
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
    # exclude_unset: a schema default sent as explicit would override the peer's model recommendations.
    body = payload.model_dump(mode = "json", exclude_none = True, exclude_unset = True)
    body = {k: v for k, v in body.items() if not k.startswith("_") and k not in _LOCAL_ONLY_FIELDS}
    body["model"] = model
    if payload.permission_mode == "off" and not getattr(payload, "_off_confirm_opt_out", False):
        # The validator's False would reach the peer as an explicit opt-out of the no-sandbox gate.
        body.pop("confirm_tool_calls", None)
    enabled = body.get("enabled_tools")
    if isinstance(enabled, list):
        local_ui = _local_ui_tool_names()
        body["enabled_tools"] = [name for name in enabled if name not in local_ui]
    return body


MCP_UI_SENTINEL = "__MCP_UI__:"


def _drop_mcp_ui(result: str) -> str:
    from core.inference.mcp_client import _drop_forged_ui_sentinels
    return _drop_forged_ui_sentinels(result)


def relay_sse_line(
    line: str,
    on_approval: Callable[[str], None],
    deep_research: bool = True,
) -> str:
    """The line to relay, or "" to drop it."""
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
    if (
        payload.get("type") in ("tool_start", "skill_load")
        and isinstance(approval_id, str)
        and approval_id
    ):
        on_approval(approval_id)
    wrapped = payload.get("_toolEvent")
    events = (payload, wrapped) if isinstance(wrapped, dict) else (payload,)
    # Its handoff starts a run on this machine, so only a turn that offered the tool may make one.
    if not deep_research and any(e.get("tool_name") == "deep_research" for e in events):
        return ""
    changed = False
    for event in events:
        # Browser actions drive this machine's tab, so none from a peer get through.
        if event.pop("browser_action", None) is not None:
            changed = True
        # An MCP App view loads from this machine's MCP servers, which the peer's may not be.
        result = event.get("result")
        if isinstance(result, str) and MCP_UI_SENTINEL in result:
            event["result"] = _drop_mcp_ui(result)
            changed = True
    if not changed:
        return line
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


# approval_id -> (account, base URL, headers) of the remote run that parked it.
_pending_approvals: dict[str, tuple[str, str, dict]] = {}


def remember_approval(approval_id: str, account_id: str, base_url: str, headers: dict) -> None:
    _pending_approvals[approval_id] = (account_id, base_url, dict(headers))


def forget_approval(approval_id: str) -> None:
    _pending_approvals.pop(approval_id, None)


async def forward_approval_call(
    http: httpx.AsyncClient, approval_id: Optional[str], account_id: str, path: str, body: dict
) -> Optional[tuple[int, Any]]:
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


async def cancel_remote_run(
    http: httpx.AsyncClient, base_url: str, headers: dict, cancel_id: str
) -> None:
    """Best effort: a proxy or tunnel can keep the upstream open after this side closes it."""
    try:
        await http.post(
            _native_server_path(base_url, "/api/inference/cancel"),
            headers = headers,
            json = {"cancel_id": cancel_id},
            timeout = _PROBE_TIMEOUT,
            follow_redirects = False,
        )
    except httpx.HTTPError:
        pass


_cancel_tasks: set = set()


def cancel_remote_run_soon(
    http: httpx.AsyncClient, base_url: str, headers: dict, cancel_id: str
) -> None:
    import asyncio

    task = asyncio.get_running_loop().create_task(
        cancel_remote_run(http, base_url, headers, cancel_id)
    )
    _cancel_tasks.add(task)
    task.add_done_callback(_cancel_tasks.discard)


# Files a remote tool wrote live in its sandbox: session_id -> (account, base URL, headers).
_REMOTE_SESSIONS_MAX = 512
_REMOTE_FILE_MAX_BYTES = 64 * 1024 * 1024
_remote_sessions: dict[str, tuple[str, str, dict]] = {}


def remember_session(session_id: str, account_id: str, base_url: str, headers: dict) -> None:
    _remote_sessions.pop(session_id, None)
    _remote_sessions[session_id] = (account_id, base_url, dict(headers))
    while len(_remote_sessions) > _REMOTE_SESSIONS_MAX:
        _remote_sessions.pop(next(iter(_remote_sessions)))


def ran_remotely(session_id: str, account_id: str) -> bool:
    target = _remote_sessions.get(session_id)
    return target is not None and target[0] == account_id


# Marks a lookup from a peer, so two Studios relaying to each other never bounce a miss.
PEER_LOOKUP_HEADER = "X-Unsloth-Peer-Lookup"


async def fetch_remote_sandbox_file(
    http: httpx.AsyncClient, session_id: str, filename: str, account_id: str
) -> Optional[bytes]:
    """``None`` unless this account ran ``session_id`` remotely and the remote has the file."""
    from urllib.parse import quote

    if (
        not ran_remotely(session_id, account_id)
        or filename.startswith("/")
        or ".." in filename.split("/")
    ):
        return None
    _, base_url, headers = _remote_sessions[session_id]
    # The query form: a session id holding "/" would be split by the peer's router in the path.
    path = f"/api/inference/sandbox/_/{quote(filename, safe = '/')}"
    try:
        async with http.stream(
            "GET",
            _native_server_path(base_url, path),
            params = {"session": session_id},
            headers = {**headers, PEER_LOOKUP_HEADER: "1"},
            timeout = httpx.Timeout(60.0, connect = 5.0),
            follow_redirects = False,
        ) as response:
            if response.status_code != 200:
                return None
            data = bytearray()
            async for chunk in response.aiter_bytes():
                data += chunk
                if len(data) > _REMOTE_FILE_MAX_BYTES:
                    return None
            return bytes(data)
    except httpx.HTTPError:
        return None


# account -> recent peers (base URL -> headers), for ids only the peer that minted them knows.
_PEERS_PER_ACCOUNT = 4
_remote_peers: dict[str, dict[str, dict]] = {}


def remember_peer(account_id: str, base_url: str, headers: dict) -> None:
    peers = _remote_peers.setdefault(account_id, {})
    peers.pop(base_url, None)
    peers[base_url] = dict(headers)
    while len(peers) > _PEERS_PER_ACCOUNT:
        peers.pop(next(iter(peers)))


async def fetch_remote_search_image(
    http: httpx.AsyncClient, image_id: str, account_id: str
) -> Optional[bytes]:
    """Callers validate ``image_id`` first; only this account's own peers are asked."""
    for base_url, headers in reversed(list(_remote_peers.get(account_id, {}).items())):
        try:
            response = await http.get(
                _native_server_path(base_url, f"/api/inference/search-images/{image_id}"),
                headers = {**headers, PEER_LOOKUP_HEADER: "1"},
                timeout = _THUMBNAIL_TIMEOUT,
                follow_redirects = False,
            )
        except httpx.HTTPError:
            continue
        if response.status_code == 200 and len(response.content) <= _REMOTE_FILE_MAX_BYTES:
            return response.content
    return None
