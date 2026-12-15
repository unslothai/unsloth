# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import contextlib
import os
import threading
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel

from auth import policy, storage
from auth.authentication import (
    authenticated_via_api_key,
    get_current_credential,
    get_current_subject,
)
from loggers import get_logger
from utils import claude_desktop as desktop
from utils import client_ip

logger = get_logger(__name__)
_lock = threading.Lock()


async def _require_owner(current_subject: str = Depends(get_current_subject)) -> None:
    await policy.require_owner()


def _require_ui_session(via_api_key: bool = Depends(authenticated_via_api_key)) -> None:
    if via_api_key:
        raise HTTPException(status_code = 403, detail = "Claude Desktop needs a Studio UI session.")


router = APIRouter(dependencies = [Depends(_require_owner), Depends(_require_ui_session)])


class ClaudeDesktopStatus(BaseModel):
    installed: bool
    connected: bool
    running: bool
    model: Optional[str] = None
    local: bool


class Switch(BaseModel):
    quit: bool = False


def _base(request: Request) -> str:
    return str(request.base_url).rstrip("/").replace("//localhost", "//127.0.0.1")


def _model() -> Optional[dict]:
    from core.inference import model_slots
    from routes.inference import _slot_model_objects

    # Desktop sends desktop.MODEL_NAME, which Studio routes to the main model, never a kept one.
    for entry in model_slots.in_slot(None, _slot_model_objects) or ():
        # /v1/messages refuses an NPU model.
        if entry.get("device") == "npu":
            continue
        if entry.get("id") and entry.get("task") is None and not entry.get("connection"):
            if entry.get("loaded") is not False:
                return entry
    return None


def _running() -> bool:
    try:
        return bool(desktop.pids())
    except OSError:
        return False


def _status(request: Request) -> ClaudeDesktopStatus:
    model = _model()
    return ClaudeDesktopStatus(
        installed = desktop.installed(),
        connected = desktop.connected() and desktop.state().get("base") == _base(request),
        running = _running(),
        model = model and model["id"],
        local = client_ip.is_direct_local_request(request),
    )


def _fail(detail: str) -> None:
    raise HTTPException(status_code = 409, detail = detail)


def _quit(allowed: bool) -> None:
    try:
        if not allowed and desktop.pids():
            _fail("Claude Desktop is open. Quit it, then try again.")
        closed = desktop.quit_app()
    except OSError as exc:
        _fail(str(exc))
    if not closed:
        _fail("Claude Desktop did not quit. Quit it completely, then try again.")


def _revoke(record: dict, username: Optional[str] = None) -> None:
    if record.get("key_id") is None:
        return
    username = record.get("username") or username
    if username:
        storage.revoke_api_key(username, int(record["key_id"]))
    else:
        # `unsloth start claude --app` records no username.
        storage.revoke_named_api_key(int(record["key_id"]), desktop.KEY_NAME)


def _this_studio() -> dict:
    import psutil
    return {"pid": os.getpid(), "started": psutil.Process().create_time()}


def _alive(holder: object) -> bool:
    try:
        import psutil

        process = psutil.Process(int(holder["pid"]))
        started = holder.get("started")
        return started is None or abs(process.create_time() - float(started)) < 1.0
    except Exception:
        return False


def _restore_and_revoke(username: Optional[str] = None) -> None:
    record = desktop.state()
    try:
        desktop.disconnect()
    finally:
        _revoke(record, username)


def _holder(record: dict) -> Optional[dict]:
    return record.get("studio") or record.get("owner")


def _switch_back(timeout: float, holder: Optional[dict] = None) -> bool:
    if not desktop.quit_app(timeout):
        return False
    # `unsloth start claude --app` doesn't take _lock and may have switched meanwhile.
    if holder is not None and _holder(desktop.state()) != holder:
        return False
    _restore_and_revoke()
    return True


def recover() -> None:
    """Switch Claude Desktop back after a Studio or `unsloth start claude --app` that died."""
    with _lock:
        holder = _holder(desktop.state())
        if holder and not _alive(holder) and _switch_back(30, holder):
            logger.info("Switched Claude Desktop back from an Unsloth session that did not exit.")


def shutdown() -> None:
    """Studio is quitting; whatever is left is switched back on the next start."""
    with _lock:
        record = desktop.state()
        holder = record.get("studio")
        if not isinstance(holder, dict) or holder.get("pid") != os.getpid():
            return
        # First, so the key never outlives this Studio even when Claude Desktop will not close.
        _revoke(record)
        # The desktop shell kills a backend still quitting after 5 seconds; Claude takes longer.
        if os.name == "nt":
            # A child process dies with this one there, and only a forced close quits Claude.
            if desktop.quit_app(10, force = True):
                desktop.disconnect()
        elif desktop.pids():
            desktop.switch_back_later(os.getpid())
        else:
            desktop.disconnect()


def _connect(base: str, username: str, generation: Optional[str], quit: bool) -> None:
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
    _quit(quit)
    _revoke(desktop.state(), username)
    try:
        key, row = storage.create_api_key(
            username = username,
            name = desktop.KEY_NAME,
            access = "inference",
            expect_gen = generation,
        )
    except storage.CredentialRotated:
        raise HTTPException(status_code = 401, detail = "Invalid or expired token")
    try:
        desktop.connect(
            base,
            key,
            model["id"],
            key_id = int(row["id"]),
            username = username,
            studio = _this_studio(),
        )
        desktop.open_app()
    except OSError as exc:
        # The record may not have been written yet, so the new key is revoked by its own id.
        storage.revoke_api_key(username, int(row["id"]))
        with contextlib.suppress(OSError):
            desktop.disconnect()
        _fail(f"Couldn't switch Claude Desktop: {exc}")


def _disconnect(username: str, quit: bool) -> None:
    _quit(quit)
    _restore_and_revoke(username)


def _locked(operation, *args) -> None:
    with _lock:
        operation(*args)


def _require_local(request: Request) -> None:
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
    request: Request,
    switch: Optional[Switch] = None,
    credential: tuple = Depends(get_current_credential),
) -> ClaudeDesktopStatus:
    _require_local(request)
    quit = bool(switch and switch.quit)
    await asyncio.to_thread(_locked, _connect, _base(request), *credential, quit)
    return await asyncio.to_thread(_status, request)


@router.post("/disconnect", response_model = ClaudeDesktopStatus)
async def disconnect_claude_desktop(
    request: Request,
    switch: Optional[Switch] = None,
    current_subject: str = Depends(get_current_subject),
) -> ClaudeDesktopStatus:
    _require_local(request)
    quit = bool(switch and switch.quit)
    await asyncio.to_thread(_locked, _disconnect, current_subject, quit)
    return await asyncio.to_thread(_status, request)
