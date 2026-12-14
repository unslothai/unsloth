# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Settings → Agents → Claude Desktop: point the Claude app on this computer at Studio and back."""

import asyncio
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel

from auth import policy, storage
from auth.authentication import authenticated_via_api_key, get_current_subject
from utils import claude_desktop as desktop
from utils import client_ip


async def _require_owner(current_subject: str = Depends(get_current_subject)) -> None:
    await policy.require_owner()


def _require_ui_session(via_api_key: bool = Depends(authenticated_via_api_key)) -> None:
    if via_api_key:
        raise HTTPException(status_code = 403, detail = "Claude Desktop needs a Studio UI session.")


router = APIRouter(dependencies = [Depends(_require_owner), Depends(_require_ui_session)])


class ClaudeDesktopStatus(BaseModel):
    installed: bool
    connected: bool
    model: Optional[str] = None
    local: bool


def _base(request: Request) -> str:
    return str(request.base_url).rstrip("/").replace("//localhost", "//127.0.0.1")


def _model() -> Optional[dict]:
    from routes.inference import _openai_model_objects
    for entry in _openai_model_objects() or ():
        if entry.get("id") and entry.get("task") is None and not entry.get("connection"):
            if entry.get("loaded") is not False:
                return entry
    return None


def _status(request: Request) -> ClaudeDesktopStatus:
    model = _model()
    return ClaudeDesktopStatus(
        installed = desktop.installed(),
        connected = desktop.connected() and desktop.state().get("base") == _base(request),
        model = model and model["id"],
        local = client_ip.is_direct_local_request(request),
    )


def _fail(detail: str) -> None:
    raise HTTPException(status_code = 409, detail = detail)


def _quit() -> None:
    try:
        closed = desktop.quit_app()
    except OSError as exc:
        _fail(str(exc))
    if not closed:
        _fail("Claude Desktop did not quit. Quit it completely, then try again.")


def _revoke(record: dict, username: str) -> None:
    if record.get("key_id") is not None:
        storage.revoke_api_key(record.get("username") or username, int(record["key_id"]))


def _connect(base: str, username: str) -> None:
    if not desktop.installed():
        _fail(
            "Claude Desktop wasn't found on this computer. Install it from https://claude.ai/download."
        )
    error = desktop.policy_error()
    if error:
        _fail(error)
    model = _model()
    if model is None:
        _fail("Load a model in Studio first.")
    if int(model.get("context_length") or 0) < desktop.MIN_CONTEXT:
        _fail(
            f"Claude Desktop needs at least {desktop.MIN_CONTEXT:,} tokens of context. "
            "Reload the model with a larger context length."
        )
    _quit()
    _revoke(desktop.state(), username)
    key, row = storage.create_api_key(username = username, name = desktop.KEY_NAME, access = "inference")
    try:
        desktop.connect(base, key, model["id"], key_id = int(row["id"]), username = username)
        desktop.open_app()
    except OSError as exc:
        _revoke(desktop.disconnect(), username)
        _fail(f"Couldn't switch Claude Desktop: {exc}")


def _disconnect(username: str) -> None:
    _quit()
    _revoke(desktop.disconnect(), username)


def _require_local(request: Request) -> None:
    # This quits and opens an app on the computer running Studio.
    if not client_ip.is_direct_local_request(request):
        raise HTTPException(
            status_code = 403,
            detail = "Connect Claude Desktop from the computer running Unsloth Studio.",
        )


@router.get("", response_model = ClaudeDesktopStatus)
async def get_claude_desktop(request: Request) -> ClaudeDesktopStatus:
    return await asyncio.to_thread(_status, request)


@router.post("/connect", response_model = ClaudeDesktopStatus)
async def connect_claude_desktop(
    request: Request, current_subject: str = Depends(get_current_subject)
) -> ClaudeDesktopStatus:
    _require_local(request)
    await asyncio.to_thread(_connect, _base(request), current_subject)
    return await asyncio.to_thread(_status, request)


@router.post("/disconnect", response_model = ClaudeDesktopStatus)
async def disconnect_claude_desktop(
    request: Request, current_subject: str = Depends(get_current_subject)
) -> ClaudeDesktopStatus:
    _require_local(request)
    await asyncio.to_thread(_disconnect, current_subject)
    return await asyncio.to_thread(_status, request)
