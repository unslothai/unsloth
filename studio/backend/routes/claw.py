# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import hashlib
import json
import mimetypes
import re
import time
from pathlib import Path
from typing import Annotated, Literal, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import ConfigDict, Field

from auth.authentication import authenticated_via_api_key, get_current_subject

from core.claw.settings import ReasoningEffort
from core.claw.workspace import TEMPLATES as MEMORY_FILES
from utils.lazy_model import BaseModel

router = APIRouter()

_PING_S = 15.0
MAX_FILES = 10
MAX_FILE_BYTES = 50 * 1024 * 1024
MAX_MEMORY_FILE_BYTES = 256 * 1024
FILE_HEADERS = {
    "Cache-Control": "private, max-age=3600",
    "X-Content-Type-Options": "nosniff",
    # Never run what the owner or the agent sent (an HTML or SVG file) as a page of Studio.
    "Content-Security-Policy": (
        "sandbox; default-src 'none'; img-src data:; style-src 'unsafe-inline'"
    ),
}


class _Body(BaseModel):
    model_config = ConfigDict(extra = "forbid")


class StartRequest(_Body):
    lease_id: Optional[str] = Field(default = None, min_length = 8, max_length = 64)
    model: Optional[str] = Field(default = None, max_length = 512)
    full_access: bool = False


class StopRequest(_Body):
    lease_id: Optional[str] = Field(default = None, max_length = 64)


class TokenRequest(_Body):
    token: str = Field(max_length = 200)


JobModel = Annotated[str, Field(max_length = 512)]


class JobPatch(_Body):
    model: Optional[JobModel] = None
    reasoning_effort: Optional[ReasoningEffort] = None
    deliver: Optional[Literal["on_finding", "always", "never"]] = None
    timeout_minutes: Optional[int] = Field(default = None, ge = 0, le = 120)
    schedule: Optional[str] = Field(default = None, min_length = 1, max_length = 200)
    goal: Optional[str] = Field(default = None, min_length = 1, max_length = 20_000)


class JobCreate(_Body):
    model: Optional[JobModel] = None
    reasoning_effort: Optional[ReasoningEffort] = None
    name: str = Field(min_length = 1, max_length = 100)
    schedule: str = Field(min_length = 1, max_length = 200)
    goal: str = Field(min_length = 1, max_length = 20_000)
    deliver: Literal["on_finding", "always", "never"] = "on_finding"


class SchedulePreview(_Body):
    schedule: str = Field(max_length = 200)


class FileWrite(_Body):
    text: str = Field(max_length = MAX_MEMORY_FILE_BYTES * 4)
    etag: Optional[str] = Field(default = None, max_length = 128)


class Decision(_Body):
    decision: Literal["allow", "deny"]


class HostRequest(_Body):
    host_id: str = Field(min_length = 8, max_length = 64)


class BrowserQuestion(_Body):
    host_id: str = Field(min_length = 8, max_length = 64)
    question_id: int
    ask: str = Field(max_length = 32)
    host: str = Field(default = "", max_length = 300)
    name: str = Field(default = "", max_length = 300)
    prompt: str = Field(default = "", max_length = 1000)
    detail: str = Field(default = "", max_length = 1000)
    run_key: Optional[str] = Field(default = None, max_length = 128)
    thread_id: Optional[str] = Field(default = None, max_length = 128)


class SummaryPanel(_Body):
    open: bool


class MenuPins(_Body):
    items: list[Literal["chat_view", "run_settings", "reboot", "delete"]] = Field(max_length = 4)


class ConversationDone(_Body):
    done: bool


class ChatView(_Body):
    view: Literal["simple", "advanced"]


class ExpandThinking(_Body):
    on: bool


class QuestionSettled(_Body):
    decision: Literal["allow", "deny", "dismissed"]


def _require_owner(via_api_key: bool) -> None:
    from utils.account_context import is_owner_context
    if via_api_key:
        raise HTTPException(
            status_code = 403, detail = "The agent can only be controlled from the Unsloth CLI or app."
        )
    if not is_owner_context():
        raise HTTPException(status_code = 403, detail = "Only the owner account can run the agent.")


async def owner(
    current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
) -> str:
    _require_owner(via_api_key)
    return current_subject


def _service(request: Request):
    from core.claw.service import get_service
    return get_service(request.app)


@router.get("/status")
async def claw_status(request: Request, subject: str = Depends(owner)):
    return await _service(request).full_status()


@router.post("/start")
async def claw_start(
    payload: StartRequest,
    request: Request,
    subject: str = Depends(owner),
):
    from core.claw.service import ClawConflict, ClawNotConfigured
    if payload.full_access:
        from auth.policy import full_access_permitted
        if not full_access_permitted():
            raise HTTPException(status_code = 403, detail = "Full access is turned off in Unsloth.")
    try:
        return await _service(request).start(
            lease_id = payload.lease_id,
            owner_subject = subject,
            model = payload.model,
            full_access = payload.full_access,
        )
    except ClawConflict as exc:
        raise HTTPException(status_code = 409, detail = str(exc)) from None
    except ClawNotConfigured as exc:
        raise HTTPException(status_code = 400, detail = str(exc)) from None


@router.post("/stop")
async def claw_stop(
    payload: StopRequest,
    request: Request,
    subject: str = Depends(owner),
):
    from core.claw.service import ClawConflict
    try:
        return await _service(request).stop(payload.lease_id, disable = payload.lease_id is None)
    except ClawConflict as exc:
        raise HTTPException(status_code = 409, detail = str(exc)) from None


@router.post("/restart")
async def claw_restart(request: Request, subject: str = Depends(owner)):
    from core.claw.service import ClawConflict, ClawNotConfigured
    try:
        return await _service(request).restart()
    except ClawConflict as exc:
        raise HTTPException(status_code = 409, detail = str(exc)) from None
    except ClawNotConfigured as exc:
        raise HTTPException(status_code = 400, detail = str(exc)) from None


@router.delete("/agent")
async def claw_erase(request: Request, subject: str = Depends(owner)):
    from core.claw.service import ClawConflict
    from routes.chat_history import delete_project

    async def remove_project(project_id: str) -> None:
        try:
            await delete_project(project_id, request, True, subject)
        except HTTPException as exc:
            if exc.status_code != 404:
                raise

    try:
        return await _service(request).erase(remove_project)
    except ClawConflict as exc:
        raise HTTPException(status_code = 409, detail = str(exc)) from None


# POST too: quick tunnels hold a streamed GET until it closes. The hidden GET is for `unsloth claw`.
@router.post("/events")
@router.get("/events", include_in_schema = False)
async def claw_events(
    request: Request,
    lease_id: Optional[str] = Query(default = None, max_length = 64),
    after: int = Query(default = 0, ge = 0),
    subject: str = Depends(owner),
):
    service = _service(request)
    queue = service.events.subscribe(lease_id)
    backlog = service.events.recent(after)

    async def stream():
        try:
            for event in backlog:
                yield f"data: {json.dumps(event)}\n\n"
            while True:
                if await request.is_disconnected():
                    return
                try:
                    event = await asyncio.wait_for(queue.get(), timeout = _PING_S)
                except asyncio.TimeoutError:
                    event = {"type": "ping", "running": service.running, "seq": service.events.seq}
                yield f"data: {json.dumps(event)}\n\n"
        finally:
            service.events.unsubscribe(queue)

    return StreamingResponse(
        stream(),
        media_type = "text/event-stream",
        headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/messages")
async def claw_message(
    request: Request,
    client_id: str = Form(..., min_length = 8, max_length = 64),
    text: str = Form(default = "", max_length = 100_000),
    files: list[UploadFile] = File(default = []),
    replaces: Optional[str] = Form(default = None, max_length = 64),
    subject: str = Depends(owner),
):
    from core.claw import store, workspace
    from core.claw.channels.base import Inbound
    from core.claw.commands import is_command
    from core.claw.files import describe_file

    service = _service(request)
    if not service.running:
        raise HTTPException(status_code = 409, detail = "The agent is stopped. Start it first.")
    stripped = text.strip()
    original = await asyncio.to_thread(_last_question, service, replaces) if replaces else None
    if is_command(stripped) and not files and original is None:
        return await _command(service, stripped, client_id)
    if not stripped and not files:
        raise HTTPException(status_code = 400, detail = "Write a message or attach a file.")
    if len(files) > MAX_FILES:
        raise HTTPException(status_code = 400, detail = f"At most {MAX_FILES} files per message.")
    key = f"studio:{client_id}"
    known = await asyncio.to_thread(store.inbound_by_key, key)
    if known is not None:
        return Response(
            json.dumps({"inbound_id": known["id"], "duplicate": True}),
            status_code = 202,
            media_type = "application/json",
        )
    saved = list(original["files"]) if original else []
    day = time.strftime("%Y-%m-%d")
    for upload in files:
        data = await upload.read(MAX_FILE_BYTES + 1)
        if len(data) > MAX_FILE_BYTES:
            raise HTTPException(status_code = 413, detail = f"{upload.filename} is over 50 MB.")
        from core.claw.channels.telegram import safe_filename

        name = safe_filename(upload.filename, "file")
        relative = await asyncio.to_thread(workspace.write_new_file, f"inbox/{day}/{name}", data)
        saved.append(await asyncio.to_thread(describe_file, relative, data, upload.content_type))
    row = await service.receive(
        Inbound(
            channel = "studio",
            key = key,
            text = text,
            files = saved,
            sent_at = store.now_ms(),
            reply_to = {"replaces": replaces} if original else None,
        )
    )
    if row is None:
        row = await asyncio.to_thread(store.inbound_by_key, key)
        if row is None:
            raise HTTPException(
                status_code = 500, detail = "The message could not be saved. Try sending it again."
            )
    return Response(
        json.dumps({"inbound_id": row["id"], "files": [f["name"] for f in saved]}),
        status_code = 202,
        media_type = "application/json",
    )


def _last_question(service, message_id: Optional[str] = None) -> dict:
    from core.claw import store
    from core.claw.conversation import THREAD_STATE_KEY
    from storage import studio_db

    thread_id = store.get_state(THREAD_STATE_KEY)
    if service.lane.turn_active or store.thread_busy(thread_id, service.telegram_binding()):
        raise HTTPException(status_code = 409, detail = "Wait for the current reply, or stop it first.")
    messages = studio_db.list_chat_messages(thread_id) if thread_id else []
    for message in reversed(messages):
        claw = (message.get("metadata") or {}).get("claw") or {}
        if message.get("role") == "user" and claw.get("inboundId"):
            if message_id in (None, message["id"]):
                return {"id": message["id"], "files": claw.get("files") or []}
    raise HTTPException(status_code = 404, detail = "This message is not in the current conversation.")


@router.post("/again")
async def claw_answer_again(
    request: Request,
    message_id: Optional[str] = Query(default = None, max_length = 64),
    subject: str = Depends(owner),
):
    from core.claw import store

    service = _service(request)
    if not service.running:
        raise HTTPException(status_code = 409, detail = "The agent is stopped. Start it first.")
    question = await asyncio.to_thread(_last_question, service, message_id)
    if not await asyncio.to_thread(store.requeue_answered, question["id"]):
        raise HTTPException(status_code = 409, detail = "This message can't be answered again.")
    service.lane.wake.set()
    service.emit_queue()
    return {"inbound_id": question["id"]}


async def _command(service, text: str, client_id: str) -> dict:
    replies: list[tuple[str, bool]] = []
    answered = False

    async def reply(line: str, markdown: bool = False) -> None:
        if answered:
            service.emit("command_reply", reply = line, markdown = markdown, client_id = client_id)
        else:
            replies.append((line, markdown))

    await service.run_command("studio", text, reply)
    answered = True
    return {
        "command": True,
        "reply": "\n\n".join(line for line, _ in replies) or None,
        "markdown": any(markdown for _, markdown in replies),
    }


@router.delete("/messages/{inbound_id}")
async def claw_unqueue(
    inbound_id: str,
    request: Request,
    subject: str = Depends(owner),
):
    from core.claw import store

    result = await asyncio.to_thread(store.remove_queued, inbound_id)
    if result == "started":
        raise HTTPException(
            status_code = 409,
            detail = "This message is already being answered. Use Stop to end the reply.",
        )
    if result == "removed":
        _service(request).emit_queue()
    return {"removed": result == "removed"}


@router.post("/turn/stop")
async def claw_turn_stop(request: Request, subject: str = Depends(owner)):
    return {"stopped": _service(request).lane.request_stop()}


@router.post("/retry")
async def claw_retry(request: Request, subject: str = Depends(owner)):
    service = _service(request)
    if not service.running:
        raise HTTPException(status_code = 409, detail = "The agent is stopped. Start it first.")
    return {"reply": await service.retry()}


@router.post("/new")
async def claw_new(
    request: Request,
    reuse_empty: bool = Query(default = False),
    subject: str = Depends(owner),
):
    service = _service(request)
    if not service.running:
        raise HTTPException(status_code = 409, detail = "The agent is stopped. Start it first.")
    return {"thread_id": await service.new_conversation("studio", reuse_empty)}


@router.post("/intro/seen")
async def claw_intro_seen(subject: str = Depends(owner)):
    from core.claw import store
    from core.claw.service import INTRO_STATE_KEY

    await asyncio.to_thread(store.set_state, INTRO_STATE_KEY, store.now_ms())
    return {"seen": True}


@router.put("/summary")
async def claw_summary(payload: SummaryPanel, subject: str = Depends(owner)):
    from core.claw import store
    from core.claw.service import SUMMARY_STATE_KEY

    await asyncio.to_thread(store.set_state, SUMMARY_STATE_KEY, payload.open)
    return {"open": payload.open}


@router.put("/menu-pins")
async def claw_menu_pins(payload: MenuPins, subject: str = Depends(owner)):
    from core.claw import store
    from core.claw.service import MENU_PINS_STATE_KEY

    items = list(dict.fromkeys(payload.items))
    await asyncio.to_thread(store.set_state, MENU_PINS_STATE_KEY, items)
    return {"items": items}


@router.put("/chat-view")
async def claw_chat_view(payload: ChatView, subject: str = Depends(owner)):
    from core.claw import store
    from core.claw.service import CHAT_VIEW_STATE_KEY

    await asyncio.to_thread(store.set_state, CHAT_VIEW_STATE_KEY, payload.view)
    return {"view": payload.view}


@router.put("/expand-thinking")
async def claw_expand_thinking(payload: ExpandThinking, subject: str = Depends(owner)):
    from core.claw import store
    from core.claw.service import EXPAND_THINKING_STATE_KEY

    await asyncio.to_thread(store.set_state, EXPAND_THINKING_STATE_KEY, payload.on)
    return {"on": payload.on}


@router.delete("/notices/{notice_id}")
async def claw_dismiss_notice(notice_id: str, subject: str = Depends(owner)):
    from core.claw.channels.studio import dismiss_notice
    return {"dismissed": await asyncio.to_thread(dismiss_notice, notice_id)}


def _conversation_view(thread: dict, current: Optional[str]) -> dict:
    from core.claw import progress
    return progress.views([thread], current)[0]


@router.get("/conversations")
async def claw_conversations(
    limit: int = Query(default = 20, ge = 1, le = 200),
    cursor: Optional[str] = Query(default = None, max_length = 200),
    query: Optional[str] = Query(default = None, max_length = 200),
    subject: str = Depends(owner),
):
    before = None
    if cursor is not None:
        created, _, thread_id = cursor.partition(":")
        if not (created.isascii() and created.isdigit()) or not thread_id:
            raise HTTPException(status_code = 400, detail = "Malformed cursor")
        before = (int(created), thread_id)

    def listing() -> dict:
        from core.claw import progress, store, titles, workspace
        from storage import studio_db

        current = store.get_state("thread_id")
        project_id = store.get_state(workspace.PROJECT_STATE_KEY)
        threads = []
        if project_id and query and query.strip():
            threads = studio_db.search_project_threads_by_start(
                project_id, limit + 1, before, *titles.matchers(query)
            )
        elif project_id:
            threads = studio_db.list_project_threads_by_start(project_id, limit + 1, before)
        items = progress.views(threads[:limit], current)
        next_cursor = None
        if len(threads) > limit:
            last = items[-1]
            next_cursor = f"{last['created_at']}:{last['thread_id']}"
        return {"current": current, "items": items, "next_cursor": next_cursor}

    return await asyncio.to_thread(listing)


def _listed_thread(thread_id: str) -> dict:
    from core.claw import store, workspace
    from storage import studio_db

    thread = studio_db.get_chat_thread(thread_id)
    project_id = store.get_state(workspace.PROJECT_STATE_KEY)
    if (
        thread is None
        or not project_id
        or thread.get("projectId") != project_id
        or thread.get("archived")
    ):
        raise HTTPException(status_code = 404, detail = "No such conversation.")
    return thread


@router.get("/conversations/{thread_id}/opening")
async def claw_conversation_opening(
    thread_id: str,
    request: Request,
    subject: str = Depends(owner),
):
    from core.claw import titles

    def read() -> dict:
        title = _listed_thread(thread_id).get("title")
        return {"title": title, "titled": titles.titled(title), **titles.opening(thread_id)}

    view = await asyncio.to_thread(read)
    model = None
    service = _service(request)
    if not view["titled"] and view["user"] and service.running:
        state = await service.models.model_state()
        model = state.get("model") if state.get("ready") else None
    return {**view, "model": model}


@router.get("/conversations/{thread_id}/progress")
async def claw_conversation_progress(thread_id: str, subject: str = Depends(owner)):
    from core.claw import progress, store
    def read() -> dict:
        view = _conversation_view(_listed_thread(thread_id), store.get_state("thread_id"))
        return {**view, "steps": progress.steps(thread_id)}

    return await asyncio.to_thread(read)


@router.put("/conversations/{thread_id}/done")
async def claw_conversation_done(
    thread_id: str,
    payload: ConversationDone,
    subject: str = Depends(owner),
):
    from core.claw import progress

    def save() -> None:
        _listed_thread(thread_id)
        progress.mark(thread_id, payload.done)

    await asyncio.to_thread(save)
    return {"done": payload.done}


@router.delete("/conversations/{thread_id}")
async def claw_delete_conversation(
    thread_id: str,
    request: Request,
    subject: str = Depends(owner),
):
    from core.claw import conversation, store
    from routes.chat_history import ChatDeleteRequest, delete_threads

    binding = _service(request).telegram_binding()

    def check() -> None:
        _listed_thread(thread_id)
        if thread_id == store.get_state(conversation.THREAD_STATE_KEY):
            raise HTTPException(
                status_code = 409,
                detail = "This is the current conversation. Start a new one before deleting it.",
            )
        if store.thread_busy(thread_id, binding):
            raise HTTPException(
                status_code = 409,
                detail = "A message in this conversation is still being answered.",
            )

    await asyncio.to_thread(check)
    await delete_threads(ChatDeleteRequest(ids = [thread_id]), request, subject)

    await asyncio.to_thread(store.delete_state, conversation.USAGE_PREFIX + thread_id)
    return {"deleted": True}


@router.get("/settings")
async def claw_settings(subject: str = Depends(owner)):
    from core.claw import config as claw_config
    from core.claw import settings

    try:
        config = await asyncio.to_thread(claw_config.load_config, apply_env = False)
    except ValueError as exc:
        raise HTTPException(status_code = 400, detail = str(exc)) from None
    return settings.view(config)


@router.patch("/settings")
async def claw_patch_settings(request: Request, subject: str = Depends(owner)):
    from pydantic import ValidationError

    from core.claw import config as claw_config
    from core.claw import settings

    try:
        patch = await request.json()
    except ValueError:
        raise HTTPException(status_code = 422, detail = "The body must be JSON.") from None
    if not isinstance(patch, dict):
        raise HTTPException(status_code = 422, detail = "The body must be an object.")
    from auth.policy import full_access_permitted

    if patch.get("access") == "full" and not full_access_permitted():
        raise HTTPException(status_code = 403, detail = "Full access is turned off in Unsloth.")
    try:
        updated = await asyncio.to_thread(
            claw_config.update_config, lambda on_disk: settings.apply_patch(on_disk, patch)
        )
    except ValidationError as exc:
        raise HTTPException(status_code = 422, detail = _validation_text(exc)) from None
    except ValueError as exc:
        raise HTTPException(status_code = 422, detail = str(exc)) from None
    await _service(request).apply_settings(patch)
    return settings.view(updated)


def _validation_text(exc) -> str:
    parts = []
    for error in exc.errors():
        where = ".".join(str(item) for item in error.get("loc") or ())
        parts.append(f"{where}: {error.get('msg')}" if where else str(error.get("msg")))
    return "; ".join(parts) or "Invalid settings."


@router.put("/telegram/token")
async def claw_set_token(
    payload: TokenRequest,
    request: Request,
    subject: str = Depends(owner),
):
    from core.claw import config as claw_config
    from core.claw.channels.telegram import TelegramClient

    if claw_config.token_from_env():
        raise HTTPException(
            status_code = 409,
            detail = f"The bot token is set by {claw_config.TOKEN_ENV} and cannot be changed here.",
        )
    token = payload.token.strip()
    if not re.fullmatch(r"\d+:[A-Za-z0-9_-]{30,}", token):
        raise HTTPException(
            status_code = 400,
            detail = "That isn't a bot token. Copy the whole token from @BotFather: digits, a "
            "colon, then about 35 letters and digits.",
        )
    config = await asyncio.to_thread(claw_config.load_config)
    client = TelegramClient(token, config["telegram"]["api_base"])
    try:
        me = await client.get_me()
    except Exception as exc:
        from core.claw.channels.telegram import redact_token
        raise HTTPException(
            status_code = 400,
            detail = "Telegram didn't accept this token. Check it in @BotFather. "
            f"({redact_token(str(exc), token)})",
        ) from None
    finally:
        await client.close()
    username = str(me.get("username") or "")
    await asyncio.to_thread(_save_token, token, me.get("id"), username)
    service = _service(request)
    await service.reload_telegram_config()
    return {"bot_username": username}


def _save_token(token: str, bot_id, username: str) -> None:
    from core.claw import config as claw_config
    from core.claw import store
    from core.claw.channels.telegram_channel import BOT_STATE_KEY, _token_key

    known = store.get_state(BOT_STATE_KEY) or {}
    claw_config.save_token(token)

    def change(on_disk: dict) -> None:
        telegram = on_disk.setdefault("telegram", {})
        if not isinstance(known, dict) or known.get("id") != bot_id:
            telegram["owner_user_id"] = None
            telegram["owner_chat_id"] = None
        telegram["bot_username"] = username

    claw_config.update_config(change)
    store.set_state(BOT_STATE_KEY, {"token": _token_key(token), "id": bot_id, "username": username})


@router.delete("/telegram/token")
async def claw_remove_token(request: Request, subject: str = Depends(owner)):
    from core.claw import config as claw_config

    if claw_config.token_from_env():
        raise HTTPException(
            status_code = 409,
            detail = f"The bot token is set by {claw_config.TOKEN_ENV} and cannot be removed here.",
        )

    def remove() -> None:
        claw_config.remove_token()
        claw_config.update_config(
            lambda on_disk: on_disk.setdefault("telegram", {}).update(
                {"owner_user_id": None, "owner_chat_id": None, "bot_username": ""}
            )
        )

    await asyncio.to_thread(remove)
    await _service(request).reload_telegram_config()
    return {"removed": True}


@router.post("/telegram/pairing")
async def claw_pair(request: Request, subject: str = Depends(owner)):
    from core.claw import config as claw_config
    from core.claw.channels import telegram_pairing

    token = claw_config.load_token()
    if not token:
        raise HTTPException(status_code = 409, detail = "Save a bot token first.")
    config = await asyncio.to_thread(claw_config.load_config)
    service = _service(request)
    username = (service.telegram.bot_username if service.telegram else "") or config[
        "telegram"
    ].get("bot_username")
    if not username:
        raise HTTPException(status_code = 409, detail = "Save the bot token again.")
    previous = telegram_pairing.current()
    if previous is not None and previous.task is not None and not previous.task.done():
        previous.state = "cancelled"
        previous.task.cancel()
        # Its end turns Telegram on again, and two readers of one bot are refused (409).
        await asyncio.wait({previous.task}, timeout = 15)
    await service.pause_telegram()
    session = telegram_pairing.PairingSession(token, config["telegram"]["api_base"], username)
    telegram_pairing.set_current(session)
    session.task = asyncio.create_task(session.run(service.pairing_done), name = "claw-pairing")
    service.emit("pairing", **session.view())
    return session.view()


@router.get("/telegram/pairing")
async def claw_pairing_state(subject: str = Depends(owner)):
    from core.claw.channels import telegram_pairing
    return telegram_pairing.session_view() or {"state": "none", "expires_at": None}


@router.delete("/telegram/pairing")
async def claw_cancel_pairing(request: Request, subject: str = Depends(owner)):
    from core.claw.channels import telegram_pairing

    session = telegram_pairing.current()
    if session is None or session.state != "waiting":
        return {"cancelled": False}
    session.state = "cancelled"
    if session.task is not None:
        session.task.cancel()
    await _service(request).reload_telegram_config()
    return {"cancelled": True}


@router.delete("/telegram/owner")
async def claw_unpair(request: Request, subject: str = Depends(owner)):
    from core.claw import config as claw_config

    def unpair() -> None:
        claw_config.update_config(
            lambda on_disk: on_disk.setdefault("telegram", {}).update(
                {"owner_user_id": None, "owner_chat_id": None}
            )
        )

    await asyncio.to_thread(unpair)
    await _service(request).reload_telegram_config()
    return {"unpaired": True}


@router.get("/jobs")
async def claw_jobs(request: Request, subject: str = Depends(owner)):
    return await asyncio.to_thread(_jobs_view, _service(request))


def _jobs_view(service, slug: Optional[str] = None) -> dict:
    from core.claw import config as claw_config
    from core.claw import jobs, store, workspace
    from core.claw.models import model_problem
    from core.claw.schedule_text import describe_schedule

    items = []
    heartbeat = None
    latest = store.latest_runs()
    for job in store.list_jobs() if slug is None else [store.get_job(slug)]:
        runner = service.runner
        going = service.running and job["id"] not in runner.stopping
        live = runner.live.get(job["id"]) if going else None
        recent = latest.get(job["id"])
        view = {
            "slug": job["slug"],
            "title": job["title"],
            "kind": job["kind"],
            "schedule": describe_schedule(job["schedule"])
            if job["schedule"].get("kind") != "once" or isinstance(job["schedule"].get("at"), str)
            else "once",
            "spec": job["schedule"],
            "enabled": job["enabled"],
            "finished": jobs.is_finished(job),
            "completed": jobs.is_finished(job) or job["completedAt"] is not None,
            "created_at": job["createdAt"],
            "deliver": job["deliver"],
            "timeout_minutes": -(-int(job["timeoutS"] or 0) // 60),
            "next_run_at": job["nextRunAt"] if job["enabled"] else None,
            "failures": job["consecutiveFailures"],
            "running": {"thread_id": live[0], "run_id": live[1]} if live else None,
            "last_run": _run_view(recent) if recent else None,
            "model": runner.own_model(job) if job["kind"] == "job" else None,
            "model_problem": model_problem(runner.own_model(job)),
            "reasoning_effort": job["reasoningEffort"],
        }
        if job["slug"] == jobs.HEARTBEAT_SLUG and job["kind"] == "heartbeat":
            heartbeat = view
        else:
            items.append(view)
    try:
        config = service.config if service.running else claw_config.load_config()
    except ValueError:
        config = {}
    beat = config.get("heartbeat") or {}
    tasks = workspace.heartbeat_tasks() if store.get_state(workspace.PROJECT_STATE_KEY) else []
    return {
        "jobs": items,
        "heartbeat": {
            "enabled": bool(beat.get("enabled")),
            "every_minutes": int(beat.get("every_minutes") or 30),
            "quiet_start": beat.get("quiet_start"),
            "quiet_end": beat.get("quiet_end"),
            "next_run_at": heartbeat["next_run_at"] if heartbeat else None,
            "running": heartbeat["running"] if heartbeat else None,
            "last_run": heartbeat["last_run"] if heartbeat else None,
            "tasks": tasks,
            "model": beat.get("model"),
            "model_problem": model_problem(beat.get("model")),
        },
    }


def _run_view(run: dict) -> dict:
    return {
        "id": run["id"],
        "status": run["status"],
        "outcome": run["outcome"],
        "source": run["source"],
        "started_at": run["startedAt"],
        "finished_at": run["finishedAt"],
        "thread_id": run["threadId"],
        "message": run["message"],
        "error": run["error"],
        "error_code": run["errorCode"],
        "delivered": run["delivered"],
        "retry_at": run["retryAt"],
        "model": run["model"],
    }


def _manage_job(action: str, slug: str, tz: str, **fields) -> str:
    from core.claw import jobs

    message = jobs.manage({"action": action, "name": slug, **fields}, tz)
    if message.startswith("Error: "):
        raise HTTPException(status_code = 409, detail = message.removeprefix("Error: "))
    return message


def _job_or_404(slug: str) -> dict:
    from core.claw import store

    job = store.get_job(slug)
    if job is None:
        raise HTTPException(status_code = 404, detail = f"No job named {slug}.")
    return job


def _time_zone(service) -> str:
    from core.claw import config as claw_config
    if service.running:
        return service.timezone
    try:
        return str(claw_config.load_config().get("timezone") or "UTC")
    except ValueError:
        return "UTC"


def _job_view(service, slug: str) -> dict:
    return next(item for item in _jobs_view(service, slug)["jobs"] if item["slug"] == slug)


def _jobs_moved(service) -> None:
    if service.running and service.runner.wake is not None:
        service.runner.wake.set()
    service.emit("jobs_changed")


@router.post("/jobs", status_code = 201)
async def claw_job_create(
    payload: JobCreate,
    request: Request,
    subject: str = Depends(owner),
):
    from core.claw import jobs

    service = _service(request)

    def create() -> dict:
        from core.claw import config as claw_config

        config = service.config if service.running else claw_config.load_config()
        try:
            job = jobs.create(
                payload.name,
                payload.schedule,
                payload.goal,
                payload.deliver,
                _time_zone(service),
                timeout_s = int((config.get("jobs") or {}).get("default_timeout_s") or 0),
                model = (payload.model or "").strip() or None,
                reasoning_effort = payload.reasoning_effort,
            )
        except jobs.JobError as exc:
            raise HTTPException(status_code = 409, detail = str(exc)) from None
        return _job_view(service, job["slug"])

    view = await asyncio.to_thread(create)
    _jobs_moved(service)
    return view


@router.post("/schedule/preview")
async def claw_schedule_preview(
    payload: SchedulePreview,
    request: Request,
    subject: str = Depends(owner),
):
    from core.claw import jobs
    from core.claw.schedule_text import ScheduleTextError, describe_schedule, parse_schedule_text

    tz = await asyncio.to_thread(_time_zone, _service(request))
    try:
        schedule = parse_schedule_text(payload.schedule, tz)
        first = jobs._first_run(schedule, tz)
    except ScheduleTextError as exc:
        return {"schedule": None, "next_run_at": None, "error": exc.reason}
    except jobs.JobError as exc:
        return {"schedule": None, "next_run_at": None, "error": str(exc)}
    return {"schedule": describe_schedule(schedule), "next_run_at": first, "error": None}


@router.get("/jobs/{slug}")
async def claw_job_detail(
    slug: str,
    request: Request,
    subject: str = Depends(owner),
):
    from core.claw import workspace
    def read() -> dict:
        job = _job_or_404(slug)
        if job["kind"] != "job":
            raise HTTPException(status_code = 404, detail = f"No job named {slug}.")
        goal, focus = workspace.read_job_goal(slug)
        view = _job_view(_service(request), slug)
        return {**view, "goal": goal, "focus": focus, "state": workspace.read_job_state(slug)}

    return await asyncio.to_thread(read)


@router.get("/jobs/{slug}/runs")
async def claw_job_runs(
    slug: str,
    limit: int = Query(default = 20, ge = 1, le = 50),
    subject: str = Depends(owner),
):
    from core.claw import store

    job = await asyncio.to_thread(_job_or_404, slug)
    runs = await asyncio.to_thread(store.recent_runs, job["id"], limit)
    return {"runs": [_run_view(run) for run in runs]}


@router.post("/jobs/{slug}/{action}")
async def claw_job_action(
    slug: str,
    action: Literal["run", "pause", "resume", "stop", "complete"],
    request: Request,
    subject: str = Depends(owner),
):
    from core.claw import store

    job = await asyncio.to_thread(_job_or_404, slug)
    service = _service(request)
    if action == "stop":
        return {"message": await service.runner.stop(slug)}
    verb = "pause" if action == "complete" else action
    message = await asyncio.to_thread(_manage_job, verb, slug, _time_zone(service))
    if action == "complete":
        await asyncio.to_thread(store.update_job, job["id"], completedAt = store.now_ms())
    _jobs_moved(service)
    return {"message": message}


@router.patch("/jobs/{slug}")
async def claw_job_patch(
    slug: str,
    payload: JobPatch,
    request: Request,
    subject: str = Depends(owner),
):
    from core.claw import store

    job = await asyncio.to_thread(_job_or_404, slug)
    fields: dict = {}
    if payload.deliver is not None:
        fields["deliver"] = payload.deliver
    if payload.timeout_minutes is not None:
        fields["timeoutS"] = payload.timeout_minutes * 60
    if "model" in payload.model_fields_set:
        fields["model"] = (payload.model or "").strip() or None
    if "reasoning_effort" in payload.model_fields_set:
        fields["reasoningEffort"] = payload.reasoning_effort
    service = _service(request)
    text = {
        key: value
        for key, value in (("schedule", payload.schedule), ("goal", payload.goal))
        if value is not None
    }

    def save() -> dict:
        # First: a schedule or goal that is refused must leave the rest unchanged too.
        if text:
            _manage_job("update", slug, _time_zone(service), **text)
        if fields:
            store.update_job(job["id"], **fields)
        return _job_view(service, slug)

    view = await asyncio.to_thread(save)
    _jobs_moved(service)
    return view


@router.delete("/jobs/{slug}")
async def claw_job_delete(
    slug: str,
    request: Request,
    subject: str = Depends(owner),
):
    await asyncio.to_thread(_job_or_404, slug)
    service = _service(request)
    message = await asyncio.to_thread(_manage_job, "delete", slug, service.timezone)
    _jobs_moved(service)
    return {"message": message}


def _workspace_ready() -> str:
    from core.claw import workspace

    workspace.ensure_project()
    workspace.seed_templates()
    directory = workspace.workspace_dir()
    if not directory:
        raise HTTPException(status_code = 409, detail = "The agent's workspace is not available.")
    return directory


def _file_cap(name: str) -> Optional[int]:
    from core.claw import workspace
    return workspace.file_cap(name)


def _etag(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:32]


def _read_memory(name: str) -> bytes:
    from core.claw import workspace

    try:
        data = workspace.read_file(name, MAX_MEMORY_FILE_BYTES)
    except FileNotFoundError:
        return b""
    except OSError:
        raise HTTPException(status_code = 409, detail = f"{name} is not a regular file.") from None
    if data is None:
        raise HTTPException(status_code = 413, detail = f"{name} is over 256 KB.")
    return data


@router.get("/files")
async def claw_files(subject: str = Depends(owner)):
    def listing() -> dict:
        from core.claw import workspace

        _workspace_ready()
        out = []
        for name in MEMORY_FILES:
            try:
                data = _read_memory(name)
            except HTTPException:
                data = b""
            out.append(
                {
                    "name": name,
                    "size": len(data),
                    "cap": _file_cap(name),
                    "etag": _etag(data),
                    "learned": workspace.learned(name, data.decode("utf-8", "replace")),
                }
            )
        return {"files": out}

    return await asyncio.to_thread(listing)


@router.get("/made-files")
async def claw_made_files(subject: str = Depends(owner)):
    from core.claw import tools
    return {"files": await asyncio.to_thread(tools.made_files)}


@router.get("/files/{name}")
async def claw_file(name: str, subject: str = Depends(owner)):
    if name not in MEMORY_FILES:
        raise HTTPException(status_code = 404, detail = "Not one of the agent's memory files.")

    def read() -> dict:
        _workspace_ready()
        data = _read_memory(name)
        return {
            "name": name,
            "text": data.decode("utf-8", "replace"),
            "etag": _etag(data),
            "cap": _file_cap(name),
        }

    return await asyncio.to_thread(read)


@router.put("/files/{name}")
async def claw_write_file(
    name: str,
    payload: FileWrite,
    request: Request,
    subject: str = Depends(owner),
):
    if name not in MEMORY_FILES:
        raise HTTPException(status_code = 404, detail = "Not one of the agent's memory files.")
    data = payload.text.encode("utf-8")
    if len(data) > MAX_MEMORY_FILE_BYTES:
        raise HTTPException(status_code = 413, detail = f"{name} would be over 256 KB.")

    from core.claw import workspace

    def write() -> bytes:
        _workspace_ready()
        current = _read_memory(name)
        if payload.etag is not None and payload.etag != _etag(current):
            raise HTTPException(
                status_code = 409, detail = "The agent changed this file after you opened it."
            )
        workspace._write(name, payload.text)
        return current

    before = await asyncio.to_thread(write)
    if name == "USER.md":
        # Jobs run on the setting, not on the note: a zone picked in the note has to move it too.
        zone = workspace.note_zone(payload.text)
        if zone and zone != workspace.note_zone(before.decode("utf-8", "replace")):
            await _follow_note_zone(request, zone)
    return {"etag": _etag(data)}


async def _follow_note_zone(request: Request, zone: str) -> None:
    from core.claw import config as claw_config
    from core.claw import settings

    patch = {"timezone": zone}
    try:
        await asyncio.to_thread(
            claw_config.update_config, lambda on_disk: settings.apply_patch(on_disk, patch)
        )
    except ValueError:  # The note is free text: it may not name a real zone.
        return
    await _service(request).apply_settings(patch)


@router.get("/attachments/workspace/{path:path}")
async def claw_workspace_file(path: str, subject: str = Depends(owner)):
    from core.claw import workspace

    clean = path.replace("\\", "/").lstrip("/")
    if not clean or any(part in ("", ".", "..") for part in clean.split("/")):
        raise HTTPException(status_code = 404, detail = "Not found.")

    try:
        data = await asyncio.to_thread(workspace.read_file, clean, MAX_FILE_BYTES)
    except OSError:
        raise HTTPException(status_code = 404, detail = "Not found.") from None
    if data is None:
        raise HTTPException(status_code = 413, detail = f"{clean} is over 50 MB.")
    return _bytes_response(data, Path(clean).name)


@router.get("/attachments/sent/{folder}/{name}")
async def claw_sent_file(
    folder: str,
    name: str,
    subject: str = Depends(owner),
):
    from core.claw import config as claw_config
    from core.claw.tools import SENT_DIR

    if (
        not re.fullmatch(r"[0-9a-f]{32}", folder)
        or "/" in name
        or "\\" in name
        or name in (".", "..")
    ):
        raise HTTPException(status_code = 404, detail = "Not found.")
    root = (claw_config.claw_home() / SENT_DIR).resolve()
    target = root / folder / name
    try:
        real = target.resolve(strict = True)
    except OSError:
        raise HTTPException(status_code = 404, detail = "Not found.") from None
    if real.parent.parent != root or not real.is_file() or target.is_symlink():
        raise HTTPException(status_code = 404, detail = "Not found.")
    return FileResponse(
        real,
        media_type = mimetypes.guess_type(name)[0] or "application/octet-stream",
        filename = name,
        content_disposition_type = "inline",
        headers = FILE_HEADERS,
    )


def _bytes_response(data: bytes, name: str) -> Response:
    from urllib.parse import quote
    mime = mimetypes.guess_type(name)[0] or "application/octet-stream"
    return Response(
        data,
        media_type = mime,
        headers = {
            "Content-Disposition": f"inline; filename*=UTF-8''{quote(name)}",
            **FILE_HEADERS,
        },
    )


@router.get("/approvals")
async def claw_approvals(request: Request, subject: str = Depends(owner)):
    return {"approvals": [item.view() for item in _service(request).broker.pending()]}


@router.post("/approvals/{key}")
async def claw_decide(
    key: str,
    payload: Decision,
    request: Request,
    subject: str = Depends(owner),
):
    result = await _service(request).broker.decide(key, payload.decision, "studio")
    return {"result": "done" if result == "done" else "stale"}


@router.post("/browser/host")
async def claw_browser_host(
    payload: HostRequest,
    request: Request,
    subject: str = Depends(owner),
):
    return _service(request).hosts.register(payload.host_id)


@router.delete("/browser/host/{host_id}")
async def claw_browser_unhost(
    host_id: str,
    request: Request,
    subject: str = Depends(owner),
):
    _service(request).hosts.unregister(host_id)
    return {"ok": True}


@router.post("/browser/questions")
async def claw_browser_question(
    payload: BrowserQuestion,
    request: Request,
    subject: str = Depends(owner),
):
    service = _service(request)
    turn = service.turn_info_for(payload.thread_id)
    request_ = service.broker.open_browser(payload.model_dump(), turn)
    if request_ is None:
        return {"key": None, "decision": "deny"}
    return {"key": request_.key}


@router.post("/browser/questions/{key}/settled")
async def claw_browser_question_settled(
    key: str,
    payload: QuestionSettled,
    request: Request,
    subject: str = Depends(owner),
):
    service = _service(request)
    outcome = {"allow": "allowed", "deny": "denied", "dismissed": "cancelled"}[payload.decision]
    await service.broker.settle(key, outcome, "studio")
    return {"ok": True}
