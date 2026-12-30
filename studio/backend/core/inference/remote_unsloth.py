# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import hashlib
import json
import time
from contextlib import asynccontextmanager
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
# Past the peer's 20 s cold-thumbnail deadline.
_THUMBNAIL_TIMEOUT = httpx.Timeout(30.0, connect = 5.0)
_REMOTE_FILE_TIMEOUT = httpx.Timeout(60.0, connect = 5.0)
_probe_cache: dict[tuple[str, str], tuple[float, Optional[str]]] = {}

PEER_UNREACHABLE = "unreachable"
PEER_REFUSED_KEY = "refused_key"
PEER_TOOLS_OFF = "tools_off"
PEER_UNSUPPORTED = "unsupported"

_PROBLEM_TEXT = {
    PEER_UNREACHABLE: "It could not be reached. Check that Unsloth is running there, then try again.",
    PEER_REFUSED_KEY: "It refused this connection's API key. Tools need a Full access key from it.",
    PEER_TOOLS_OFF: "Tools are turned off there (it was started with --disable-tools).",
    PEER_UNSUPPORTED: "It does not support this yet. Update Unsloth there, then try again.",
}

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
        "confirm_paid_images",
        "create_image_server",
        "temporary_chat",
        "temporary_chat_draft",
        "run_tools_locally",
    }
)


def handshake_url(base_url: str) -> str:
    return _native_server_path(base_url, CAPABILITIES_PATH)


def chat_url(base_url: str) -> str:
    return _native_server_path(base_url, "/v1/chat/completions")


def build_handshake(
    *,
    studio_version: str,
    tools: bool,
    images: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    return {
        "object": HANDSHAKE_OBJECT,
        "protocol_version": PROTOCOL_VERSION,
        "studio_version": studio_version,
        "capabilities": {"tools": bool(tools)},
        **({"images": images} if images is not None else {}),
    }


def handshake_problem(body: Any) -> Optional[str]:
    if not isinstance(body, dict) or body.get("object") != HANDSHAKE_OBJECT:
        return PEER_UNSUPPORTED
    version = body.get("protocol_version")
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        return PEER_UNSUPPORTED
    capabilities = body.get("capabilities")
    tools = capabilities.get("tools") if isinstance(capabilities, dict) else None
    if tools is True:
        return None
    return PEER_TOOLS_OFF if tools is False else PEER_UNSUPPORTED


async def remote_tools_problem(
    http: httpx.AsyncClient,
    base_url: str,
    headers: dict,
    *,
    recheck: bool = False,
) -> Optional[str]:
    credential = hashlib.sha256(json.dumps(sorted(headers.items())).encode("utf-8")).hexdigest()
    key = (base_url, credential)
    now = time.monotonic()
    cached = _probe_cache.get(key)
    if cached is not None and now - cached[0] < _PROBE_TTL_S and not (recheck and cached[1]):
        return cached[1]
    try:
        response = await _peer_request(http, "GET", handshake_url(base_url), headers = headers)
        if response.status_code == 200:
            problem = handshake_problem(response.json())
        elif response.status_code in (401, 403):
            problem = PEER_REFUSED_KEY
        elif response.status_code >= 500:
            problem = PEER_UNREACHABLE
        else:
            problem = PEER_UNSUPPORTED
    except (httpx.HTTPError, httpx.InvalidURL):
        problem = PEER_UNREACHABLE
    except ValueError:
        problem = PEER_UNSUPPORTED
    for stale in [k for k, (at, _) in _probe_cache.items() if now - at >= _PROBE_TTL_S]:
        _probe_cache.pop(stale, None)
    _probe_cache[key] = (now, problem)
    return problem


def drives_this_screen(enabled_tools: Optional[list[str]]) -> bool:
    from core.inference.browser_agent import BROWSER_TOOL_NAMES
    return not (BROWSER_TOOL_NAMES | {"computer"}).isdisjoint(enabled_tools or ())


def relay_body(payload: Any, model: str) -> dict[str, Any]:
    # exclude_unset: schema defaults would override the peer's model recommendations.
    body = payload.model_dump(mode = "json", exclude_none = True, exclude_unset = True)
    body = {k: v for k, v in body.items() if not k.startswith("_") and k not in _LOCAL_ONLY_FIELDS}
    body["model"] = model
    if payload.permission_mode == "off" and not getattr(payload, "_off_confirm_opt_out", False):
        # The validator's False would reach the peer as an explicit no-sandbox opt-out.
        body.pop("confirm_tool_calls", None)
    enabled = body.get("enabled_tools")
    if isinstance(enabled, list):
        # Browser and computer use drive this machine's screen.
        from core.inference.browser_agent import BROWSER_TOOL_NAMES
        body["enabled_tools"] = [
            name for name in enabled if name != "computer" and name not in BROWSER_TOOL_NAMES
        ]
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
    if not deep_research and any(e.get("tool_name") == "deep_research" for e in events):
        return ""
    changed = False
    for event in events:
        if event.pop("browser_action", None) is not None:
            changed = True
        if event.pop("google_approval", None) is not None:
            changed = True
        result = event.get("result")
        if isinstance(result, str) and MCP_UI_SENTINEL in result:
            event["result"] = _drop_mcp_ui(result)
            changed = True
    if not changed:
        return line
    return "data: " + json.dumps(payload, separators = (",", ":"))


def tools_only_there_refusal(name: str, why: str) -> str:
    return (
        f"This message was not sent, because {name} is set to never run tools on this computer. "
        f"{_PROBLEM_TEXT.get(why, why)}"
    )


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
    async with _peer_stream(
        http,
        "POST",
        chat_url(base_url),
        headers = {**headers, "Accept": "text/event-stream"},
        json_body = body,
        timeout = timeout,
    ) as response:
        if response.status_code != 200:
            text = (await _read_capped(response, _ANSWER_MAX_BYTES) or b"").decode(
                "utf-8", "replace"
            )
            raise RemoteUnslothError(_error_message(response.status_code, text))
        # Forward ':' heartbeats: they keep a durable run's lease alive.
        async for line in aiter_sse_lines(response):
            if line.startswith(("data:", ":")):
                yield line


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
    response = await _peer_request(
        http, "POST", _native_server_path(base_url, path), headers = headers, json_body = body
    )
    try:
        content = response.json()
    except ValueError:
        content = {"detail": response.text[:300]}
    return response.status_code, content


async def cancel_remote_run(
    http: httpx.AsyncClient, base_url: str, headers: dict, cancel_id: str
) -> None:
    try:
        await _peer_request(
            http,
            "POST",
            _native_server_path(base_url, "/api/inference/cancel"),
            headers = headers,
            json_body = {"cancel_id": cancel_id},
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


_REMOTE_SESSIONS_MAX = 512
_PEERS_PER_SESSION = 4
_REMOTE_FILE_MAX_BYTES = 64 * 1024 * 1024
_remote_sessions: dict[str, dict[str, dict[str, dict]]] = {}


def remember_session(session_id: str, account_id: str, base_url: str, headers: dict) -> None:
    sessions = _remote_sessions.setdefault(account_id, {})
    peers = sessions.pop(session_id, {})
    peers.pop(base_url, None)
    peers[base_url] = dict(headers)
    while len(peers) > _PEERS_PER_SESSION:
        peers.pop(next(iter(peers)))
    sessions[session_id] = peers
    while len(sessions) > _REMOTE_SESSIONS_MAX:
        sessions.pop(next(iter(sessions)))


def ran_remotely(session_id: str, account_id: str) -> bool:
    return session_id in _remote_sessions.get(account_id, {})


# Largest honest answer: a full image queue (121 jobs, 20,000-letter prompts): 9.7 MB.
_ANSWER_MAX_BYTES = 32 * 1024 * 1024
PEER_LOOKUP_HEADER = "X-Unsloth-Peer-Lookup"
FILE_CHANGED_HEADER = "X-Unsloth-File-Changed"


# follow_redirects=False: never send our Authorization header to a redirect target.
def _peer_transport(
    headers: dict,
    json_body: Any,
    params: Optional[dict],
    timeout: Any,
    content: Optional[bytes] = None,
) -> dict:
    kwargs: dict = {"headers": headers, "timeout": timeout, "follow_redirects": False}
    if json_body is not None:
        kwargs["json"] = json_body
    if content is not None:
        kwargs["content"] = content
    if params is not None:
        kwargs["params"] = params
    return kwargs


async def _peer_request(
    http: httpx.AsyncClient,
    method: str,
    url: str,
    *,
    headers: dict,
    json_body: Any = None,
    params: Optional[dict] = None,
    timeout: Any = _PROBE_TIMEOUT,
    content: Optional[bytes] = None,
) -> httpx.Response:
    kwargs = _peer_transport(headers, json_body, params, timeout, content)
    async with http.stream(method, url, **kwargs) as response:
        data = await _read_capped(response, _ANSWER_MAX_BYTES)
    if data is None:
        raise httpx.DecodingError("The answer is too long.", request = response.request)
    kind = {k: v for k, v in response.headers.items() if k == "content-type"}
    return httpx.Response(
        response.status_code, headers = kind, content = data, request = response.request
    )


@asynccontextmanager
async def _peer_stream(
    http: httpx.AsyncClient,
    method: str,
    url: str,
    *,
    headers: dict,
    timeout: Any,
    json_body: Any = None,
    params: Optional[dict] = None,
):
    kwargs = _peer_transport(headers, json_body, params, timeout)
    async with http.stream(method, url, **kwargs) as response:
        yield response


async def _read_capped(response, limit: int = _REMOTE_FILE_MAX_BYTES) -> Optional[bytes]:
    data = bytearray()
    async for chunk in response.aiter_bytes():
        data += chunk
        if len(data) > limit:
            return None
    return bytes(data)


async def fetch_remote_sandbox_file(
    http: httpx.AsyncClient,
    session_id: str,
    filename: str,
    account_id: str,
    chat: Optional[str] = None,
    method: str = "GET",
    *,
    version: Optional[str] = None,
    limit: int = _REMOTE_FILE_MAX_BYTES,
) -> "Optional[tuple[bytes, bool]]":
    from urllib.parse import quote

    if (
        not ran_remotely(session_id, account_id)
        or filename.startswith("/")
        or ".." in filename.split("/")
    ):
        return None
    # Query form: a "/" in the session id would be split by the peer's path router.
    if version:
        path = "/api/inference/sandbox-page"
        params = {"session_id": session_id, "filename": filename, "version": version}
    else:
        path = f"/api/inference/sandbox/_/{quote(filename, safe = '/')}"
        params = {"session": session_id, **({"chat": chat} if chat else {})}
    for base_url, headers in reversed(list(_remote_sessions[account_id][session_id].items())):
        try:
            async with _peer_stream(
                http,
                method,
                _native_server_path(base_url, path),
                params = params,
                headers = {**headers, PEER_LOOKUP_HEADER: "1"},
                timeout = _REMOTE_FILE_TIMEOUT,
            ) as response:
                if response.status_code == 200:
                    data = await _read_capped(response, limit)
                    if data is None:
                        if version:
                            continue
                        return None
                    if version and hashlib.sha256(data).hexdigest() != version:
                        continue
                    return data, FILE_CHANGED_HEADER in response.headers
        except httpx.HTTPError:
            continue
    return None


async def fetch_remote_search_image(
    http: httpx.AsyncClient, image_id: str, account_id: str
) -> Optional[bytes]:
    """Callers validate ``image_id`` first."""
    peers: dict[str, dict] = {}
    for session_peers in reversed(list(_remote_sessions.get(account_id, {}).values())):
        for base_url, headers in reversed(list(session_peers.items())):
            peers.setdefault(base_url, headers)
    for base_url, headers in list(peers.items())[:_PEERS_PER_SESSION]:
        try:
            async with _peer_stream(
                http,
                "GET",
                _native_server_path(base_url, f"/api/inference/search-images/{image_id}"),
                headers = {**headers, PEER_LOOKUP_HEADER: "1"},
                timeout = _THUMBNAIL_TIMEOUT,
            ) as response:
                if response.status_code != 200:
                    continue
                data = await _read_capped(response)
        except httpx.HTTPError:
            continue
        if data is not None:
            return data
    return None
