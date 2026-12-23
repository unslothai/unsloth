# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The ASGI gate in front of the Unsloth Studio MCP app. ``/mcp`` is always mounted, so the gate is what keeps it hidden: while the owner's switch is off every request gets the same 404 as an unknown path, except that a valid full-access key is told why. Once on, a browser page from a foreign Origin is refused, and only a valid Unsloth Studio API key gets through; keyless access, UI sessions and workflow keys never do, whatever the keyless scope."""

from __future__ import annotations

import hmac
import json
import os
import re
from typing import Any, Optional

from fastapi.security.utils import get_authorization_scheme_param
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import URL
from starlette.requests import Request

from studio_mcp.caller import STATE_KEY, Caller
from utils.account_context import ROLE_OWNER
from utils.mcp_access import is_mcp_enabled

LEGACY_TOKEN_ENV = "UNSLOTH_STUDIO_MCP_TOKEN"
MOUNT = "/mcp"
HF_TOKEN_HEADER = b"x-unsloth-hf-token"
HF_TOKEN_MAX_LENGTH = 512

NEED_KEY = "Unsloth Studio MCP needs an Unsloth Studio API key (sk-unsloth-…). Create one in Settings > API."
# An unset variable reaches Studio as the text of the snippet.
UNSET_KEY = (
    "The Authorization header holds the text {token}, not a key: UNSLOTH_API_KEY is not set where "
    "this agent runs. Set it to an Unsloth Studio API key and restart the agent."
)
ONE_HEADER = "Send one Authorization header"
INVALID_KEY = "Invalid or expired API key"
WORKFLOW_KEY = "Workflow keys cannot use Unsloth Studio MCP"
INFERENCE_ONLY_KEY = "Inference only API keys cannot use Unsloth Studio MCP; use a full access key"
RETIRED_TOKEN = (
    "The MCP static token is no longer supported; use an Unsloth Studio API key (sk-unsloth-…)"
)
# Sent only to a valid full-access key while the switch is off; everyone else gets the bare 404.
OFF_HINT = (
    "Unsloth Studio MCP is off. The owner turns it on in Settings > Agents > Allow agent connections, "
    "or starts Unsloth Studio with UNSLOTH_STUDIO_ENABLE_MCP=1."
)
# The mcp SDK refuses bodies over 4 MiB from 1.29 on, as a bare 413 before any tool runs. Holding
# every version to it here keeps the limit the same everywhere and says what to send instead.
MAX_REQUEST_BYTES = 4 * 1024 * 1024
TOO_LARGE = (
    "Unsloth Studio MCP requests are limited to 4 MiB. Send larger media as an Unsloth Studio id "
    "(gallery_id, input_id, clip_id or voice_id) or, from the Unsloth Studio computer, as a file path."
)


async def _respond(send: Any, status: int, body: bytes, headers: list) -> None:
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": body})


async def send_json(
    send: Any,
    status: int,
    body: dict,
    headers: tuple = (),
) -> None:
    content_type = (b"content-type", b"application/json")
    await _respond(send, status, json.dumps(body).encode(), [content_type, *headers])


async def _unauthorized(send: Any, detail: str) -> None:
    # No resource_metadata: advertising OAuth would send agents into a login flow Studio does not have.
    await send_json(send, 401, {"detail": detail}, ((b"www-authenticate", b"Bearer"),))


def _mount_relative_path(scope: dict) -> str:
    path = scope.get("path", "")
    root = scope.get("root_path", "")
    return path[len(root) :] if root and path.startswith(root) else path


def _validate_key(token: str) -> tuple[Optional[dict], str]:
    """The key's account record, or None and why. Read-only: no account binding and no last-used write; the forwarded call does both."""
    from auth import storage

    try:
        verified = storage.validate_api_key_account(token, touch = False)
        if verified is None:
            return None, INVALID_KEY
        # Recipe and Deep Research keys carry narrower authority than every MCP tool.
        if storage.is_internal_api_key(token):
            return None, WORKFLOW_KEY
        if verified[0].get("key_access") == storage.API_KEY_ACCESS_INFERENCE:
            return None, INFERENCE_ONLY_KEY
    except Exception:
        return None, INVALID_KEY
    return verified[0], ""


async def _bounded_receive(scope: dict, receive: Any) -> Optional[Any]:
    """A receive that replays the request body, or None when the body is over MAX_REQUEST_BYTES."""
    for name, value in scope.get("headers") or []:
        if name.lower() == b"content-length":
            try:
                if int(value) > MAX_REQUEST_BYTES:
                    return None
            except ValueError:
                return None
    chunks: list[bytes] = []
    size = 0
    while True:
        message = await receive()
        if message["type"] != "http.request":
            # The client went away; let the app see the disconnect.
            pending = [message]
            break
        body = message.get("body", b"")
        size += len(body)
        if size > MAX_REQUEST_BYTES:
            return None
        chunks.append(body)
        if not message.get("more_body", False):
            pending = [{"type": "http.request", "body": b"".join(chunks), "more_body": False}]
            break

    async def replay() -> dict:
        return pending.pop(0) if pending else await receive()

    return replay


def _is_legacy_token(token: str) -> bool:
    legacy = os.environ.get(LEGACY_TOKEN_ENV, "")
    if not legacy.strip():
        return False
    return hmac.compare_digest(token.encode("utf-8"), legacy.encode("utf-8"))


def _origin_refused(scope: dict, headers: list) -> bool:
    origins = [value for name, value in headers if name.lower() == b"origin"]
    if not origins:
        return False
    from utils.origin_policy import mcp_origin_allowed

    outer = URL(scope = scope)
    return len(origins) > 1 or not mcp_origin_allowed(
        origins[0].decode("latin-1"),
        request_scheme = outer.scheme,
        request_netloc = outer.netloc,
        app_state = getattr(scope.get("app"), "state", None),
    )


async def _may_see_off_hint(scope: dict) -> bool:
    """Only one valid full-access key, from no Origin or an allowed one, reads OFF_HINT; anything else, or any error, gets the bare 404."""
    try:
        headers = scope.get("headers") or []
        if _origin_refused(scope, headers):
            return False
        authorization = [value for name, value in headers if name.lower() == b"authorization"]
        if len(authorization) != 1:
            return False
        from auth.storage import API_KEY_ACCESS_FULL, API_KEY_PREFIX
        from utils.keyless_api_access import APPROVED_DUMMY_BEARERS

        scheme, token = get_authorization_scheme_param(authorization[0].decode("latin-1"))
        if scheme.lower() != "bearer" or token in APPROVED_DUMMY_BEARERS or _is_legacy_token(token):
            return False
        if not token.startswith(API_KEY_PREFIX):
            return False
        record, _reason = await run_in_threadpool(_validate_key, token)
    except Exception:
        return False
    return record is not None and record.get("key_access") == API_KEY_ACCESS_FULL


class StudioMcpGate:
    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        if scope["type"] == "lifespan":
            await self.app(scope, receive, send)
            return
        if scope["type"] != "http":
            await send({"type": "websocket.close", "code": 4404})
            return

        # The decisions mount only matches with the trailing slash, so /mcp/decisions lands here.
        if _mount_relative_path(scope).rstrip("/") == "/decisions":
            target = URL(scope = {**scope, "path": scope["path"].rstrip("/") + "/"})
            await _respond(send, 307, b"", [(b"location", str(target).encode("latin-1"))])
            return

        if not await run_in_threadpool(is_mcp_enabled):
            if await _may_see_off_hint(scope):
                body = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32600, "message": OFF_HINT},
                    "detail": OFF_HINT,
                }
                await send_json(send, 404, body)
            else:
                await send_json(send, 404, {"detail": "Not Found"})
            return

        headers = scope.get("headers") or []
        if _origin_refused(scope, headers):
            await send_json(send, 403, {"detail": "Origin not allowed for Unsloth Studio MCP"})
            return

        authorization = [value for name, value in headers if name.lower() == b"authorization"]
        if len(authorization) > 1:
            await _unauthorized(send, ONE_HEADER)
            return
        from utils.keyless_api_access import APPROVED_DUMMY_BEARERS

        scheme, token = get_authorization_scheme_param(
            authorization[0].decode("latin-1") if authorization else ""
        )
        if scheme.lower() != "bearer" or not token or token in APPROVED_DUMMY_BEARERS:
            await _unauthorized(send, NEED_KEY)
            return
        if re.fullmatch(r"\$?\{[\w:.]{1,64}\}|\$\w{1,64}", token):
            await _unauthorized(send, UNSET_KEY.format(token = token))
            return
        if _is_legacy_token(token):
            await _unauthorized(send, RETIRED_TOKEN)
            return
        from auth.storage import API_KEY_PREFIX

        if not token.startswith(API_KEY_PREFIX):
            await _unauthorized(send, NEED_KEY)
            return
        record, reason = await run_in_threadpool(_validate_key, token)
        if record is None:
            await _unauthorized(send, reason)
            return

        hf_values = [value for name, value in headers if name.lower() == HF_TOKEN_HEADER]
        hf_token = hf_values[0].decode("latin-1").strip() if len(hf_values) == 1 else ""
        if len(hf_values) > 1 or len(hf_token) > HF_TOKEN_MAX_LENGTH:
            await send_json(
                send, 400, {"detail": "Send one X-Unsloth-HF-Token of at most 512 characters"}
            )
            return

        bounded = await _bounded_receive(scope, receive)
        if bounded is None:
            await send_json(send, 413, {"detail": TOO_LARGE})
            return

        from utils.client_ip import is_direct_local_request

        outer = URL(scope = scope)
        # Behind a root_path, Studio's own routes sit under the same prefix as /mcp.
        mounted = scope.get("root_path", "")
        prefix = mounted[: -len(MOUNT)] if mounted.endswith(MOUNT) else ""
        scope.setdefault("state", {})[STATE_KEY] = Caller(
            token = token,
            account_id = record["account_id"],
            # Host files are the owner's: a managed account stays inside its sandbox even on loopback.
            direct_local = record.get("role") == ROLE_OWNER
            and is_direct_local_request(Request(scope)),
            public_base = f"{outer.scheme}://{outer.netloc}{prefix}",
            studio_app = scope.get("app"),
            hf_token = hf_token or None,
        )
        await self.app(scope, bounded, send)
