# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""In-process Studio MCP tools; each call mints an account key, deleted when the call ends."""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextvars
import threading
import time
import weakref
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from core.inference.generation_ticket import GenerationTicket, generation_ticket
from core.inference.temporary_media import temporary_chat
from loggers import get_logger
from studio_mcp.surface import without_nulls

logger = get_logger(__name__)

STUDIO_TOOLS_MCP_PATH = "/mcp/studio-tools"
# Never dialled: mcp_client answers it in process.
STUDIO_TOOLS_MCP_URL = "http://127.0.0.1" + STUDIO_TOOLS_MCP_PATH

_KEY_MAX_S = 6 * 3600
_KEY_GRACE_S = 300.0
_DEFAULT_WAIT_S = 3600.0
_FOLLOW_MARGIN_S = 15.0
_WATCH_POLL_S = 30.0
_POLL_S = 0.25
_STOP_WAIT_S = 30.0

_studio_app: Any = None
_mcp: Any = None
_mcp_lock = threading.Lock()
_root_path: contextvars.ContextVar[str] = contextvars.ContextVar(
    "studio_tools_root_path", default = ""
)


class ChatRootPathMiddleware:
    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        token = _root_path.set((scope.get("root_path") or "").rstrip("/"))
        try:
            await self.app(scope, receive, send)
        finally:
            _root_path.reset(token)


def remember_studio_app(app: Any) -> None:
    global _studio_app
    _studio_app = app


def keyless_caller(account: Any) -> bool:
    # Keyless API access binds the owner with no credential; minting it the owner's key would widen its scope.
    return account.via_api_key and account.credential_gen is None


def chat_tools_mcp() -> Any:
    global _mcp
    with _mcp_lock:
        if _mcp is None:
            from mcp_server import create_studio_mcp
            from studio_mcp.profile import CHAT
            _mcp = create_studio_mcp(CHAT)
        return _mcp


def _mint(account: Any, limit: float) -> tuple[str, dict]:
    from auth import storage

    # The stored username, not the context's: the owner's context may carry the default name.
    record = storage.get_account_by_id(account.account_id)
    if record is None:
        raise RuntimeError("the account is missing or disabled")
    expires = datetime.now(timezone.utc) + timedelta(seconds = min(limit + _KEY_GRACE_S, _KEY_MAX_S))
    return storage.create_api_key(
        username = record.username,
        name = (
            storage.STUDIO_CHAT_TOOLS_API_KEY_NAME
            if account.via_api_key
            else storage.STUDIO_CHAT_TOOLS_KEY_NAME
        ),
        expires_at = expires.isoformat(),
        internal = True,
        expect_gen = account.credential_gen,
        # Pin to the account id: the username could name a recreated namesake.
        account_id = None if record.is_owner else record.account_id,
        # An inference only key's chat tools must not get wider access.
        access = storage.API_KEY_ACCESS_INFERENCE if account.load_policy == "never" else None,
        allowed_models = None if account.allowed_models is None else sorted(account.allowed_models),
    )


def _revoke(key_id: int) -> None:
    from auth import storage
    try:
        storage.delete_internal_api_key(key_id)
    except Exception:  # noqa: BLE001 - the key still expires on its own
        logger.exception("Could not revoke the Unsloth Studio chat tools key %s", key_id)


async def _call(
    caller: Any,
    name: str,
    args: dict,
    ticket: Optional[GenerationTicket] = None,
    config_check: Any = None,
    follow_until: Optional[float] = None,
) -> Any:
    from fastmcp import Client

    from studio_mcp.caller import bind_caller, reset_caller

    # Bound before connecting: the in-memory server task is started from this task and copies its context.
    token = bind_caller(caller)
    try:
        with generation_ticket(ticket or GenerationTicket()):
            async with Client(chat_tools_mcp()) as client:
                if config_check is not None and not await asyncio.to_thread(config_check):
                    raise RuntimeError("MCP server was updated or removed while connecting")
                result = await client.call_tool(name, args, raise_on_error = False)
                if follow_until is not None:
                    result = await _follow(caller, _FOLLOWED[name], result, follow_until)
                return result
    finally:
        reset_caller(token)


_FOLLOWED = {"generate_video": "video", "load_model": "load"}


async def _follow(caller: Any, kind: str, created: Any, follow_until: float) -> Any:
    from studio_mcp import jobs
    from studio_mcp.loading import WAIT_S_LIMIT

    job = getattr(created, "structured_content", None)
    job_id = job.get("job_id" if kind == "load" else "id") if isinstance(job, dict) else None
    if getattr(created, "is_error", False) or not job_id:
        return created
    if kind == "load" and job.get("status") != "loading":
        return created
    result = created
    while (left := follow_until - time.monotonic()) >= 1:
        try:
            read = await jobs.follow(caller, kind, job_id, wait_s = int(min(left, WAIT_S_LIMIT)))
        except Exception:  # noqa: BLE001 - a failed read still leaves the job reference to answer
            return result
        result = read
        status = (getattr(read, "structured_content", None) or {}).get("status")
        if status not in jobs.RUNNING:
            break
    return result


# A Stop during a later call also stops renders that earlier calls of the turn left running.
_turn_tickets: "weakref.WeakKeyDictionary[Any, list[GenerationTicket]]" = (
    weakref.WeakKeyDictionary()
)
_turn_lock = threading.Lock()


def _remember(cancel_event: Any, ticket: GenerationTicket) -> None:
    with _turn_lock:
        try:
            _turn_tickets.setdefault(cancel_event, []).append(ticket)
        except TypeError:
            pass


def _stop_turn(cancel_event: Any) -> None:
    with _turn_lock:
        try:
            tickets = _turn_tickets.pop(cancel_event, [])
        except TypeError:
            tickets = []
    for ticket in tickets:
        ticket.stop()


def _still_running(result: Any) -> bool:
    from studio_mcp.jobs import RUNNING
    content = getattr(result, "structured_content", None)
    return isinstance(content, dict) and content.get("status") in RUNNING


def _load_still_running(result: Any) -> bool:
    from studio_mcp.jobs import RUNNING
    content = getattr(result, "structured_content", None)
    return isinstance(content, dict) and content.get("status") in RUNNING | {"loading"}


def _watch_turn(cancel_event: Any, ticket: GenerationTicket) -> None:
    if not callable(getattr(cancel_event, "wait", None)):
        return

    def watch() -> None:
        until = time.monotonic() + _KEY_MAX_S
        while time.monotonic() < until:
            if cancel_event.wait(_WATCH_POLL_S):
                ticket.stop()
                return

    threading.Thread(target = watch, name = "chat-video-stop", daemon = True).start()


def _stop(future: Any, ticket: Any) -> None:
    # Cancelling the route alone leaves an image render running on the GPU.
    if ticket.stop():
        concurrent.futures.wait([future], timeout = _STOP_WAIT_S)
    future.cancel()


def _stop_scoped_loads(loop: Any, key: str) -> None:
    """Must run before the key is revoked."""
    from studio_mcp.loading import stop_scoped_loads
    try:
        asyncio.run_coroutine_threadsafe(stop_scoped_loads(key), loop).result(timeout = _STOP_WAIT_S)
    except Exception:  # noqa: BLE001 - the job then fails on its revoked key
        logger.warning(
            "Could not stop the loads of an Unsloth Studio chat tools call", exc_info = True
        )


def call(
    name: str,
    args: dict,
    *,
    timeout: Optional[float],
    cancel_event: Any = None,
    ui_resource_uri: Optional[str] = None,
    config_check: Any = None,
) -> str:
    """Never raises: failures are "Error: ..." text."""
    from core.inference.mcp_client import _flatten_result
    from core.inference.media_chat_tools import server_loop
    from studio_mcp.caller import Caller
    from studio_mcp.profile import CHAT
    from utils.account_context import arun_as, current_account

    if cancel_event is not None and cancel_event.is_set():
        _stop_turn(cancel_event)
        return f"Error: MCP tool '{name}' cancelled"
    account = current_account()
    if keyless_caller(account):
        return f"Error: MCP tool '{name}' failed: Unsloth Studio tools need an API key or a signed-in session."
    root_path = _root_path.get()
    app = _studio_app
    loop = server_loop()
    if app is None or loop is None:
        return (
            f"Error: MCP tool '{name}' failed: Unsloth Studio tools are not ready yet. Try again."
        )
    limit = _DEFAULT_WAIT_S if timeout is None or timeout >= 9999 else max(1.0, float(timeout))
    limit = min(limit, _KEY_MAX_S - _KEY_GRACE_S)
    try:
        key, row = _mint(account, limit)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not mint an Unsloth Studio chat tools key: %s", exc)
        return f"Error: MCP tool '{name}' failed: Unsloth Studio could not authorize this call."
    from core.inference.llama_keepwarm import current_request_counted
    from core.inference.load_policy import forget_counted_parent, note_counted_parent

    if current_request_counted():
        note_counted_parent(row["id"])
    try:
        # Minting can outlast an edit or delete of the row.
        if config_check is not None and not config_check():
            return f"Error: MCP tool '{name}' failed: MCP server was updated or removed"
        if cancel_event is not None and cancel_event.is_set():
            _stop_turn(cancel_event)
            return f"Error: MCP tool '{name}' cancelled"
        caller = Caller(
            token = key,
            account_id = account.account_id,
            direct_local = False,
            public_base = root_path,
            studio_app = app,
            hf_token = None,
            profile = CHAT,
            may_load = account.load_policy != "never",
            temporary_chat = temporary_chat.get(),
        )
        # Empty context: another request's fastmcp HTTP request on this thread would outrank the bound caller.
        ticket = GenerationTicket()
        if cancel_event is not None:
            _remember(cancel_event, ticket)
        deadline = time.monotonic() + limit
        future = contextvars.Context().run(
            asyncio.run_coroutine_threadsafe,
            arun_as(
                account,
                _call(
                    caller,
                    name,
                    args,
                    ticket,
                    config_check,
                    **({"follow_until": deadline - _FOLLOW_MARGIN_S} if name in _FOLLOWED else {}),
                ),
            ),
            loop,
        )
        while not future.done():
            if cancel_event is not None and cancel_event.is_set():
                _stop(future, ticket)
                _stop_turn(cancel_event)
                return f"Error: MCP tool '{name}' cancelled"
            if time.monotonic() >= deadline:
                _stop(future, ticket)
                return f"Error: MCP tool '{name}' timed out after {limit:g}s"
            concurrent.futures.wait([future], timeout = _POLL_S)
        try:
            result = future.result()
        except concurrent.futures.CancelledError:
            return f"Error: MCP tool '{name}' cancelled"
        except Exception as exc:  # noqa: BLE001
            logger.exception("Unsloth Studio chat tool %s failed", name)
            return f"Error: MCP tool '{name}' failed: {exc}"
        if name == "generate_video" and cancel_event is not None and _still_running(result):
            _watch_turn(cancel_event, ticket)
        if name == "load_model" and _load_still_running(result):
            return (
                f"Error: MCP tool 'load_model' did not finish within {limit:g}s, so this call stopped waiting. "
                "A download it started keeps running, and an image or video load already under way may still "
                "finish; check list_models(loaded_only=true) before calling load_model again."
            )
        return _flatten_result(without_nulls(result), ui_resource_uri)
    finally:
        # Here, not on the loop: a cancelled or timed-out call still loses its key at once.
        forget_counted_parent(row["id"])
        if name == "load_model":
            _stop_scoped_loads(loop, key)
        _revoke(row["id"])
