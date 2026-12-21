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
    url = request.base_url
    listener = request.scope.get("server")
    if url.hostname == "localhost" and listener and listener[0] in ("127.0.0.1", "::1"):
        host = "[::1]" if listener[0] == "::1" else "127.0.0.1"
        url = url.replace(hostname = host)
    return str(url).rstrip("/")


def _model() -> Optional[dict]:
    from core.inference import model_slots
    from routes.inference import _slot_model_objects, _status_is_embedding, get_llama_cpp_backend

    def primary_models():
        llama = get_llama_cpp_backend()
        if llama.is_loaded and _status_is_embedding(llama):
            return []
        return _slot_model_objects()

    for entry in model_slots.in_slot(None, primary_models) or ():
        if (
            entry.get("device") != "npu"
            and entry.get("id")
            and entry.get("task") is None
            and not entry.get("connection")
            and entry.get("loaded") is not False
        ):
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
        if not allowed:
            if desktop.pids():
                _fail("Claude Desktop is open. Quit it, then try again.")
            return
        closed = desktop.quit_app()
    except OSError as exc:
        _fail(str(exc))
    if not closed:
        _fail("Claude Desktop did not quit. Quit it completely, then try again.")


def _revoke(record: dict) -> bool:
    if record.get("key_id") is None:
        return True
    key = desktop.profile_key(record)
    if key is None:
        # Claude Desktop sealed the profile key, or it is already gone. The
        # proof we recorded at creation authorizes revoking by row id.
        return storage.revoke_desktop_key(int(record["key_id"]), record.get("key_proof"))
    return bool(
        storage.revoke_matching_api_key(int(record["key_id"]), key, record.get("key_proof"))
    )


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


def recover() -> None:
    with _lock:
        record = desktop.state()
        holder = record.get("studio") or record.get("owner")
        if not holder or _alive(holder) or not _revoke(record):
            return
        if desktop.restore_when_closed(record):
            logger.info("Switched Claude Desktop back from an Unsloth session that did not exit.")


def shutdown() -> None:
    with _lock:
        record = desktop.state()
        holder = record.get("studio")
        if not isinstance(holder, dict) or holder.get("pid") != os.getpid():
            return
        if _revoke(record):
            desktop.restore_when_closed(record)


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
    window = int(model.get("context_length") or model.get("max_context_length") or 0)
    if window <= 0:
        _fail("Load a model with a known context length in Studio first.")
    _quit(quit)
    previous = desktop.state()
    if not _revoke(previous):
        _fail(
            "Could not verify the previous Claude Desktop key. Disconnect from its original Unsloth installation first."
        )
    try:
        key, row = storage.create_api_key(
            username = username,
            name = desktop.KEY_NAME,
            access = "inference",
            expect_gen = generation,
        )
    except storage.CredentialRotated:
        raise HTTPException(status_code = 401, detail = "Invalid or expired token")
    proof = None
    try:
        proof = storage.desktop_key_proof(int(row["id"]), key)
        desktop.connect(
            base,
            key,
            model["id"],
            expected = previous,
            window = window,
            key_id = int(row["id"]),
            key_created_at = row.get("created_at"),
            key_proof = proof,
            username = username,
            studio = _this_studio(),
        )
        desktop.open_app(window)
    except OSError as exc:
        storage.revoke_api_key(username, int(row["id"]))
        with contextlib.suppress(OSError):
            record = desktop.state()
            if proof and record.get("key_proof") == proof:
                desktop.disconnect(desktop._session_digest(record))
        _fail(f"Couldn't switch Claude Desktop: {exc}")


def _disconnect(quit: bool) -> None:
    _quit(quit)
    record = desktop.state()
    if not _revoke(record):
        _fail(
            "Could not verify the Claude Desktop key. Disconnect from its original Unsloth installation."
        )
    try:
        desktop.disconnect(desktop._session_digest(record))
    except OSError as exc:
        _fail(f"Could not restore Claude Desktop. Retry disconnect: {exc}")


def _open() -> None:
    if not desktop.installed():
        _fail(
            "Claude Desktop wasn't found on this computer. Install it from https://claude.ai/download."
        )
    if not desktop.connected() or not desktop.state().get("base"):
        _fail("Connect Claude Desktop first.")
    model = _model()
    window = int(
        (model or {}).get("context_length") or (model or {}).get("max_context_length") or 0
    )
    try:
        desktop.open_app(window)
    except OSError as exc:
        _fail(f"Couldn't open Claude Desktop: {exc}")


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


@router.post("/open", response_model = ClaudeDesktopStatus)
async def open_claude_desktop(request: Request) -> ClaudeDesktopStatus:
    _require_local(request)
    await asyncio.to_thread(_locked, _open)
    return await asyncio.to_thread(_status, request)


@router.post("/disconnect", response_model = ClaudeDesktopStatus)
async def disconnect_claude_desktop(
    request: Request, switch: Optional[Switch] = None
) -> ClaudeDesktopStatus:
    _require_local(request)
    quit = bool(switch and switch.quit)
    await asyncio.to_thread(_locked, _disconnect, quit)
    return await asyncio.to_thread(_status, request)
