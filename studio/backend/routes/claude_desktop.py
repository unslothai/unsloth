# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import contextlib
import os
import threading
from typing import Optional
from urllib.parse import urlsplit

from fastapi import APIRouter, Depends, HTTPException, Request

from auth import policy, storage
from auth.authentication import (
    authenticated_via_api_key,
    get_current_credential,
    get_current_subject,
)
from loggers import get_logger
from utils import claude_desktop as desktop
from utils import client_ip
from utils.lazy_model import BaseModel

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
    notice: Optional[str] = None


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


def _window(model: dict) -> int:
    return int(model.get("context_length") or model.get("max_context_length") or 0)


def _switched_notice(model: Optional[dict]) -> Optional[str]:
    """Claude Desktop reads its model name and context only at launch."""
    record = desktop.state()
    opened, window = record.get("model"), record.get("window")
    if not model or not opened or not window:
        return None
    same = opened == model["id"] or opened.startswith(f"{model['id']}:")
    if same and window == _window(model):
        return None
    return (
        f"Claude Desktop is still set up for {opened} ({window:,} tokens). Disconnect, then connect "
        f"again to use {model['id']} ({_window(model):,} tokens)."
    )


def _status(request: Request) -> ClaudeDesktopStatus:
    model = _model()
    connected = desktop.connected() and desktop.state().get("base") == _base(request)
    running = _running()
    return ClaudeDesktopStatus(
        installed = desktop.installed(),
        connected = connected,
        notice = _switched_notice(model) if connected and running else None,
        running = running,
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
    key_id = int(record["key_id"])
    key = desktop.profile_key(record)
    return bool(
        key and storage.revoke_matching_api_key(key_id, key, record.get("key_proof"))
    ) or storage.revoke_desktop_key(
        key_id, record.get("key_created_at"), record.get("key_row_proof")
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


def _still_serves(record: dict, port: Optional[int]) -> bool:
    key_id = record.get("key_id")
    if not record.get("studio") or key_id is None or record.get("pending_key"):
        return False
    base = urlsplit(record.get("base", ""))
    return (
        port == (base.port or (443 if base.scheme == "https" else 80))
        and desktop.connected()
        # By row: Claude Desktop may have sealed the key in its profile.
        and storage.desktop_key_active(int(key_id), record.get("key_created_at"))
        and _running()
    )


def recover(port: Optional[int] = None) -> None:
    with _lock:
        record = desktop.state()
        holder = record.get("studio") or record.get("owner")
        if not holder or _alive(holder):
            return
        # An open app reads its key only at launch, so it keeps this one across a Studio restart.
        if _still_serves(record, port) and desktop.adopt(record, _this_studio()):
            return
        if not _revoke(record):
            return
        if desktop.restore_when_closed(record):
            logger.info("Switched Claude Desktop back from an Unsloth session that did not exit.")


def shutdown() -> None:
    with _lock:
        record = desktop.state()
        holder = record.get("studio")
        if not isinstance(holder, dict) or holder.get("pid") != os.getpid():
            return
        if _running():
            desktop.restore_when_closed(record, keep_key = True)
        elif _revoke(record):
            desktop.restore_when_closed(record)


def _require_installed() -> None:
    if not desktop.installed():
        _fail(
            "Claude Desktop wasn't found on this computer. Install it from https://claude.ai/download."
        )


def _loaded_model() -> tuple[dict, int]:
    model = _model()
    if model is None:
        _fail("Load a model in Studio first.")
    window = _window(model)
    if window <= 0:
        _fail("Load a model with a known context length in Studio first.")
    if desktop.compacts_at(window) < desktop.PROMPT_TOKENS:
        native = int(model.get("native_context_length") or 0)
        advice = "Load a model with a longer context."
        if not native or desktop.compacts_at(native) >= desktop.PROMPT_TOKENS:
            advice = (
                "Raise the context length in Run settings to at least 40,960, or load a model "
                "with a longer context."
            )
        _fail(
            f"{model['id']} is loaded with {window:,} tokens of context, too few for Claude Desktop: "
            f"its own instructions and tools take about {desktop.PROMPT_TOKENS:,}. {advice}"
        )
    return model, window


def _connect(base: str, username: str, generation: Optional[str], quit: bool) -> None:
    _require_installed()
    error = desktop.policy_error()
    if error:
        _fail(error)
    model, window = _loaded_model()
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
            purpose = storage.CLAUDE_DESKTOP_API_KEY_PURPOSE,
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
            key_id = int(row["id"]),
            key_created_at = row.get("created_at"),
            key_proof = proof,
            key_row_proof = storage.desktop_key_proof(int(row["id"]), row.get("created_at")),
            username = username,
            studio = _this_studio(),
            model = model["id"],
            window = window,
        )
        desktop.open_app(window)
    except OSError as exc:
        storage.revoke_api_key(username, int(row["id"]))
        with contextlib.suppress(OSError):
            record = desktop.state()
            if proof and record.get("key_proof") == proof:
                desktop.disconnect(desktop._session_digest(record))
        _fail(f"Couldn't switch Claude Desktop: {exc}")


def _open(base: str) -> None:
    _require_installed()
    record = desktop.state()
    if not desktop.connected() or record.get("base") != base:
        _fail("Claude Desktop isn't connected to Unsloth. Connect it first.")
    key_id = record.get("key_id")
    if key_id is not None and not storage.desktop_key_active(
        int(key_id), record.get("key_created_at")
    ):
        _fail("The Claude Desktop key was revoked. Disconnect, then connect again.")
    model, window = _loaded_model()
    try:
        closed = not desktop.pids()
    except OSError:
        closed = False
    try:
        if closed:
            desktop.set_model(record, model["id"], window)
        desktop.open_app(window)
    except OSError as exc:
        _fail(f"Couldn't open Claude Desktop: {exc}")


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
    await asyncio.to_thread(_locked, _open, _base(request))
    return await asyncio.to_thread(_status, request)


@router.post("/disconnect", response_model = ClaudeDesktopStatus)
async def disconnect_claude_desktop(
    request: Request, switch: Optional[Switch] = None
) -> ClaudeDesktopStatus:
    _require_local(request)
    quit = bool(switch and switch.quit)
    await asyncio.to_thread(_locked, _disconnect, quit)
    return await asyncio.to_thread(_status, request)
