# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os

import asyncio
import json
import re
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Annotated, Any, Literal, Optional

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import ConfigDict, Field, ValidationError

from auth.authentication import get_current_subject
from auth import policy
from state import active_generations, run_subscribers, unattended_runs
from utils.account_context import current_account, current_account_id, run_as
from core.inference.chat_generation_runs import detach_embedded_media
from core.inference.llama_keepwarm import inference_lifecycle_gate
from core.inference.message_content import verified_inline_pastes
from models.inference import ChatCompletionRequest
from core.inference.providers import answers_decisions_only
from hub.services.models import account_access
from storage import chat_generation_runs_db as db
from core.characters.cards import MAX_SHORT_CHARS
from storage import characters_db
from storage import providers_db
from utils.api_errors import safe_validation_errors
from utils.current_date_prompt_settings import (
    CURRENT_DATE_TIMEZONE_HEADER,
    CURRENT_DATE_TIMEZONE_OFFSET_HEADER,
)
from utils.lazy_model import BaseModel

router = APIRouter()


def _encode_json(value: Any) -> str:
    """chat_generation_runs_db must store event payloads with these same JSON options."""
    return json.dumps(value, ensure_ascii = False, separators = (",", ":"))


_EVENT_WAIT_EXECUTOR = ThreadPoolExecutor(
    max_workers = 32,
    thread_name_prefix = "chat-generation-events",
)
_SENSITIVE_KEYS = {
    "accesskey",
    "authorization",
    "encryptionkey",
    "password",
    "privatekey",
    "secret",
    "secretkey",
    "signingkey",
    "sshkey",
    "token",
    "apikey",
    "credential",
    "credentials",
    "encryptedapikey",
}
_SENSITIVE_SUFFIXES = (
    "token",
    "secret",
    "password",
    "credential",
    "credentials",
)
_EXTERNAL_ROUTING_FIELDS = {
    "provider_id",
    "provider_type",
    "external_model",
    "encrypted_api_key",
    "provider_base_url",
}
# Top-level new attachments are served on the live stream.
_MEDIA_FIELDS = {
    "image_base64",
    "audio_base64",
    "extra_audio_base64",
    "video_base64",
    "mcp_image",
}
_SQLITE_MAX_INTEGER = 9_223_372_036_854_775_807
_ENVELOPE_MAX_DEPTH = 64
# Past either limit a chat counts as holding credentials.
_ENVELOPE_MAX_NODES = 100_000
_ENVELOPE_MAX_JSON_CHARS = 8_000_000


class AssistantRoleplay(BaseModel):
    model_config = ConfigDict(extra = "forbid")
    kind: Literal["reply"] = "reply"
    speakerId: str = Field(min_length = 1, max_length = characters_db.MAX_ID_CHARS)
    speakerName: str = Field(default = "", max_length = MAX_SHORT_CHARS)
    plan: Optional[list[Annotated[str, Field(max_length = characters_db.MAX_ID_CHARS)]]] = Field(
        default = None, max_length = characters_db.MAX_CAST
    )
    model: Optional[Annotated[str, Field(max_length = 1000)]] = None
    modelFallback: Optional[bool] = None


class CreateChatGenerationRun(BaseModel):
    model_config = ConfigDict(extra = "forbid")
    runId: str = Field(min_length = 1, max_length = 128, pattern = r"^[A-Za-z0-9_-]+$")
    threadId: str = Field(min_length = 1, max_length = 256)
    userMessageId: str = Field(min_length = 1, max_length = 256)
    assistantMessageId: str = Field(min_length = 1, max_length = 256)
    requestPayload: dict[str, Any]
    researchSettings: dict[str, Any] | None = None
    # Cancel the run once no tab has followed it for a while.
    stopWhenUnattended: bool = False
    # Stored on the reply at run creation, so it survives stops and reloads.
    assistantRoleplay: Optional[AssistantRoleplay] = None
    assistantClaudeParent: Optional[str] = Field(default = None, pattern = r"^[0-9a-f]{64}$")


def _normalized_key(key: object) -> str:
    return re.sub(r"[^a-z0-9]", "", str(key).casefold())


def _is_sensitive_key(key: object) -> bool:
    normalized = _normalized_key(key)
    return normalized in _SENSITIVE_KEYS or normalized.endswith(_SENSITIVE_SUFFIXES)


# Matches non-key strings too: requiring the colon is quadratic on a cut-off script.
_JSON_TEXT_STRING = re.compile(r'"([^"\\]*(?:\\.[^"\\]*)*)("\s*:)?')


def _contains_sensitive_json_key_text(value: str) -> bool:
    for match in _JSON_TEXT_STRING.finditer(value):
        if match.group(2) is None:
            continue
        try:
            key = json.loads(f'"{match.group(1)}"')
        except (json.JSONDecodeError, TypeError):
            key = match.group(1)
        if _is_sensitive_key(key):
            return True
    return False


def _contains_sensitive_key(value: object) -> bool:
    stack: list[tuple[object, int]] = [(value, 0)]
    nodes = 0
    decoded_chars = 0
    while stack:
        item, depth = stack.pop()
        nodes += 1
        if depth > _ENVELOPE_MAX_DEPTH or nodes > _ENVELOPE_MAX_NODES:
            return True
        if isinstance(item, dict):
            for key, nested in item.items():
                if _is_sensitive_key(key):
                    return True
                stack.append((nested, depth + 1))
        elif isinstance(item, (list, tuple)):
            stack.extend((nested, depth + 1) for nested in item)
        elif isinstance(item, str):
            candidate = item.lstrip()
            if not candidate.startswith(("{", "[", '"')):
                continue
            decoded_chars += len(candidate)
            if decoded_chars > _ENVELOPE_MAX_JSON_CHARS:
                return True
            try:
                decoded = json.loads(candidate)
            except json.JSONDecodeError:
                if _contains_sensitive_json_key_text(candidate):
                    return True
                continue
            except (MemoryError, RecursionError):
                return True
            stack.append((decoded, depth + 1))
    return False


# The UI retries this turn on the live stream on this detail.
EXTERNAL_LEGACY_DETAIL = "This connection's chat runs use the legacy streaming path"


def _admit_saved_connection(raw: dict[str, Any], request: Request | None) -> None:
    """Runs persist requests, so browser-sent keys or headers stay on the live stream."""
    provider_id = raw.get("provider_id")
    external_model = raw.get("external_model")
    if (
        request is None
        or raw.get("encrypted_api_key")
        or raw.get("extra_headers")
        or not isinstance(provider_id, str)
        or not provider_id.strip()
        or not isinstance(external_model, str)
        or not external_model.strip()
    ):
        raise HTTPException(status_code = 400, detail = EXTERNAL_LEGACY_DETAIL)
    from auth.authentication import request_admitted_without_credential
    from routes.inference import (
        _request_has_api_key,
        _request_is_saved_credential_workflow,
        _request_may_use_saved_provider_key,
    )

    # The producer runs without the caller's credential, so the proxy's caller gates apply here.
    if request_admitted_without_credential(request):
        raise HTTPException(
            status_code = 403,
            detail = "External providers can only be used from the Unsloth UI or with an API key.",
        )
    if not _request_may_use_saved_provider_key(request):
        raise HTTPException(status_code = 400, detail = EXTERNAL_LEGACY_DETAIL)
    provider = providers_db.get_provider(provider_id)
    if (
        provider is None
        or not provider["is_enabled"]
        or answers_decisions_only(provider["provider_type"], provider.get("api_type"))
    ):
        raise HTTPException(status_code = 400, detail = EXTERNAL_LEGACY_DETAIL)
    # The proxy's subscription gate is stricter: `unsloth start` keys pass the saved-key gate.
    via_agent_key = _request_has_api_key(request) and not _request_is_saved_credential_workflow(
        request
    )
    if provider["provider_type"] == "openai_codex" and via_agent_key:
        raise HTTPException(
            status_code = 403,
            detail = "ChatGPT subscriptions are available only to Unsloth UI and internal workflows.",
        )
    if provider["provider_type"] == "claude_agent" and (
        via_agent_key or account_access.managed_account()
    ):
        raise HTTPException(
            status_code = 403,
            detail = "Claude Agent is available only to the installation owner in the Studio UI.",
        )
    account_access.require_connection_model_allowed(provider, external_model)


def _sanitize_request(
    payload: CreateChatGenerationRun, http_request: Request | None = None
) -> dict[str, Any]:
    raw = dict(payload.requestPayload)
    unknown = set(raw) - set(ChatCompletionRequest.model_fields)
    if unknown:
        raise HTTPException(
            status_code = 400,
            detail = f"Unsupported durable request fields: {', '.join(sorted(unknown))}",
        )
    try:
        request = ChatCompletionRequest.model_validate(raw)
    except ValidationError as exc:
        raise HTTPException(
            status_code = 422,
            detail = safe_validation_errors(exc.errors()),
        ) from exc
    # Otherwise an unservable part is queued at 202 and fails unseen by the caller.
    from routes.inference import (
        _admit_tool_access,
        _messages_have_embedded_image,
        _messages_have_input_audio,
        _message_video_urls,
        _reject_unsupported_content_parts,
        _request_video_rejection,
        _studio_audio_replay_parts,
    )

    _admit_tool_access(request)
    _reject_unsupported_content_parts(request)

    # Message content is user data; scan every other persisted field for credentials.
    durable_config = {
        key: value
        for key, value in raw.items()
        if key != "messages" and key not in _EXTERNAL_ROUTING_FIELDS and value is not None
    }
    message_envelopes = [
        {
            key: value
            for key, value in message.items()
            if key not in {"content", "reasoning_content"}
        }
        for message in raw.get("messages", [])
        if isinstance(message, dict)
    ]
    if _contains_sensitive_key(durable_config) or _contains_sensitive_key(message_envelopes):
        raise HTTPException(status_code = 400, detail = "Credentials cannot be persisted")
    external = any(raw.get(field) not in (None, "") for field in _EXTERNAL_ROUTING_FIELDS)
    if external:
        _admit_saved_connection(raw, http_request)
    # Earlier turns' media is detached before persistence.
    latest_user = max(
        (index for index, message in enumerate(request.messages) if message.role == "user"),
        default = 0,
    )
    if (
        any(raw.get(field) not in (None, "") for field in _MEDIA_FIELDS)
        or (
            _messages_have_input_audio(request.messages)
            and (external or not _studio_audio_replay_parts(request))
        )
        or _messages_have_embedded_image(request.messages[latest_user:])
        or _message_video_urls(request.messages[latest_user:])
    ):
        raise HTTPException(
            status_code = 400,
            detail = "Media chat runs use the legacy streaming path",
        )
    if rejection := _request_video_rejection(request):
        raise HTTPException(status_code = rejection[0], detail = rejection[1])
    from routes.inference import _checkpoint_recall_may_enable_tools, _effective_enable_tools

    request = request.model_copy(update = {"thread_id": payload.threadId})

    # Default on, because env scoping proved unreliable across launchers.
    _durable_tools = os.environ.get("UNSLOTH_STUDIO_DURABLE_TOOL_TURNS", "1").strip().lower() in (
        "1",
        "true",
        "yes",
    )
    # Parenthesize the or-chain: `A and B or C` parses as `(A and B) or C`.
    if not _durable_tools and (
        raw.get("tools")
        or request.enable_tools is True
        or bool(request.mcp_enabled)
        or _effective_enable_tools(request) is True
        or _checkpoint_recall_may_enable_tools(request)
    ):
        raise HTTPException(
            status_code = 400,
            detail = "Tool-enabled chat runs use the legacy streaming path",
        )
    if (request.n or 1) != 1:
        raise HTTPException(status_code = 400, detail = "Durable chat runs require n=1")
    # External: dump only client-set fields, or defaults like top_k=20 reach the provider.
    sanitized = request.model_dump(mode = "json", exclude_none = True, exclude_unset = external)
    if request.permission_mode == "off" and not request._off_confirm_opt_out:
        # A persisted False reads as explicit opt-out and skips the no-sandbox confirm gate.
        sanitized.pop("confirm_tool_calls", None)
    for field in ("encrypted_api_key",) if external else _EXTERNAL_ROUTING_FIELDS:
        sanitized.pop(field, None)
    sanitized["stream"] = True
    sanitized["thread_id"] = payload.threadId
    sanitized["cancel_id"] = payload.runId
    sanitized["generation_run_id"] = payload.runId
    if payload.researchSettings is not None:
        settings = payload.researchSettings.copy()
        pastes = settings.pop("inlinePastes", [])
        allowed = {
            "inferenceRequest",
            "instructions",
            "ragScope",
            "mcpSources",
            "budgets",
            "websitePolicy",
            "stopWhenUnattended",
            "pastedText",
        }
        if (
            not request.deep_research_armed
            or set(settings) - allowed
            or not isinstance(pastes, list)
            or len(pastes) > 100
            or not all(isinstance(text, str) for text in pastes)
            or not isinstance(settings.get("instructions"), (str, type(None)))
            or _contains_sensitive_key({k: v for k, v in settings.items() if k != "instructions"})
        ):
            raise HTTPException(status_code = 400, detail = "Invalid research handoff settings")
        if pastes and not external and request.messages:
            if verified := verified_inline_pastes(sanitized["messages"][latest_user], pastes):
                settings["inlinePastes"] = verified
        sanitized["research_handoff"] = settings
    return sanitized


def _timezone_headers(request: Request) -> dict[str, str]:
    return {
        name: value
        for name in (CURRENT_DATE_TIMEZONE_HEADER, CURRENT_DATE_TIMEZONE_OFFSET_HEADER)
        if 0 < len(value := request.headers.get(name, "").strip()) <= 64
    }


def _answer(run: dict[str, Any]) -> dict[str, Any]:
    """Of the messages sent, only a reply being continued: a reload of the page reads that one back."""
    request = run["requestPayload"]
    messages = request.get("messages") if isinstance(request, dict) else None
    if not isinstance(messages, list):
        return run
    kept = [m for m in messages[-1:] if isinstance(m, dict) and m.get("role") == "assistant"]
    return {**run, "requestPayload": {**request, "messages": kept}}


def _run_frame(run_id: str) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    run = db.get_run(run_id)
    return run, None if run is None else _encode_json(_answer(run))


def _require_run(run_id: str) -> dict[str, Any]:
    run = db.get_run(run_id)
    if run is None:
        raise HTTPException(status_code = 404, detail = "Chat generation run not found")
    return run


def _require_run_exists(run_id: str) -> None:
    if db.get_run_state(run_id) is None:
        raise HTTPException(status_code = 404, detail = "Chat generation run not found")


def cancel_account_run(request: Request, run_id: str, *, supervisor_name: str) -> None:
    """Never stash the cancel: another account may legitimately reuse a bare cancel ID."""
    if policy.installation_has_managed_accounts():
        active_generations.cancel_run(run_id, account_id = current_account_id())
        if supervisor_name == "chat_generation_supervisor":
            return
    supervisor = getattr(request.app.state, supervisor_name, None)
    if supervisor is not None:
        supervisor.cancel(run_id)
    elif supervisor_name == "chat_generation_supervisor":
        from routes.inference import _cancel_by_cancel_id_or_stash
        active_generations.cancel_run(run_id)
        _cancel_by_cancel_id_or_stash(run_id)


def _watch_unattended(request: Request, run_id: str) -> None:
    account = current_account()

    def settled() -> bool:
        run = run_as(account, db.get_run, run_id)
        return run is None or run["status"] in db.TERMINAL_STATUSES or bool(run["cancelRequested"])

    async def cancel() -> None:
        run = await asyncio.to_thread(run_as, account, db.request_cancel, run_id)
        if (
            run is not None
            and run["status"] in {"cancelling", "cancelled"}
            and (
                getattr(request.app.state, "chat_generation_supervisor", None) is not None
                or policy.installation_has_managed_accounts()
            )
        ):
            # On the loop: the supervisor's cancel may cancel its asyncio task.
            run_as(
                account,
                cancel_account_run,
                request,
                run_id,
                supervisor_name = "chat_generation_supervisor",
            )

    # Must match the account id the events stream stamps.
    unattended_runs.watch(run_id, current_account_id() or "", settled = settled, cancel = cancel)


def _require_available_supervisor_run_id(run_id: str) -> None:
    """Legacy start() no-ops on a held bare ID, so refuse a foreign active slot."""
    if policy.installation_has_managed_accounts():
        for entry in active_generations.snapshot():
            if entry["run_id"] == run_id:
                policy.require_account_scope(entry.get("account_id"))


def _value_error_http_exception(exc: ValueError) -> HTTPException:
    """Map a create_run ValueError to a 400.

    The user message may simply not be persisted yet (autosave still in
    flight). Tag it so the UI can retry instead of treating every 400 as a
    durable-admission policy denial.
    """
    if str(exc) == db.USER_MESSAGE_NOT_PERSISTED_MESSAGE:
        return HTTPException(
            status_code = 400,
            detail = {
                "code": "user_message_not_persisted",
                "message": str(exc),
            },
        )
    return HTTPException(status_code = 400, detail = str(exc))


def _event_cursor(after: int | None, last_event_id: str | None) -> int:
    if after is not None and after > _SQLITE_MAX_INTEGER:
        raise HTTPException(status_code = 400, detail = "Event cursor is too large")
    header_after = 0
    if last_event_id:
        if re.fullmatch(r"[0-9]+", last_event_id, flags = re.ASCII) is None:
            raise HTTPException(status_code = 400, detail = "Last-Event-ID must be an integer")
        max_text = str(_SQLITE_MAX_INTEGER)
        normalized = last_event_id.lstrip("0") or "0"
        if len(normalized) > len(max_text) or (
            len(normalized) == len(max_text) and normalized > max_text
        ):
            raise HTTPException(status_code = 400, detail = "Event cursor is too large")
        header_after = int(normalized)
    return max(after or 0, header_after)


@router.post("", status_code = 202)
async def create_chat_generation_run(
    payload: CreateChatGenerationRun,
    request: Request,
    current_subject: str = Depends(get_current_subject),
):
    sanitized = await asyncio.to_thread(_sanitize_request, payload, request)
    media = await asyncio.to_thread(detach_embedded_media, sanitized)
    from routes.inference import CHAT_MODEL_HEADER, _request_has_api_key, _request_used_api_key

    sanitized[db.API_MONITOR_ORIGIN_FIELD] = _request_used_api_key(request)
    if (
        request.headers.get(CHAT_MODEL_HEADER) == "1"
        and not sanitized.get("provider_id")
        and not current_account().via_api_key
        and not _request_has_api_key(request)
    ):
        sanitized[db.CHAT_MODEL_FIELD] = True
    if timezone_headers := _timezone_headers(request):
        sanitized[db.TIMEZONE_HEADERS_FIELD] = timezone_headers
    # Serialize with model lifecycle so a run never registers mid-swap.
    async with inference_lifecycle_gate():
        _require_available_supervisor_run_id(payload.runId)
        try:
            run, created = await asyncio.to_thread(
                db.create_run,
                run_id = payload.runId,
                owner_subject = current_subject,
                thread_id = payload.threadId,
                user_message_id = payload.userMessageId,
                assistant_message_id = payload.assistantMessageId,
                request_payload = sanitized,
                roleplay = (
                    payload.assistantRoleplay.model_dump(exclude_none = True)
                    if payload.assistantRoleplay
                    else None
                ),
                claude_parent = payload.assistantClaudeParent,
            )
        except db.ChatGenerationConflictError as exc:
            raise HTTPException(status_code = 409, detail = str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code = 404, detail = "Thread not found") from exc
        except ValueError as exc:
            raise _value_error_http_exception(exc) from exc
        except sqlite3.IntegrityError as exc:
            raise HTTPException(status_code = 409, detail = "Generation run conflicts") from exc
        supervisor = getattr(request.app.state, "chat_generation_supervisor", None)
        if supervisor is not None and run["status"] == "queued":
            supervisor.start(
                run["id"],
                thread_id = run["threadId"],
                model = run["requestPayload"].get("model"),
                media = media,
                external = bool(run["requestPayload"].get("provider_id")),
            )
    if payload.stopWhenUnattended and run["status"] not in db.TERMINAL_STATUSES:
        _watch_unattended(request, run["id"])
    return {**_answer(run), "created": created}


@router.get("/active")
def active_chat_generation_runs(
    thread_id: str = Query(alias = "threadId"), current_subject: str = Depends(get_current_subject)
):
    return {"runs": [_answer(run) for run in db.list_active(thread_id)]}


@router.get("/{run_id}")
def get_chat_generation_run(run_id: str, current_subject: str = Depends(get_current_subject)):
    return _answer(_require_run(run_id))


@router.post("/{run_id}/cancel")
def cancel_chat_generation_run(
    run_id: str,
    request: Request,
    current_subject: str = Depends(get_current_subject),
):
    _require_run_exists(run_id)
    run = db.request_cancel(run_id)
    if run is None:
        raise HTTPException(status_code = 404, detail = "Chat generation run not found")
    if run["status"] in {"cancelling", "cancelled"} and (
        getattr(request.app.state, "chat_generation_supervisor", None) is not None
        or policy.installation_has_managed_accounts()
    ):
        cancel_account_run(request, run_id, supervisor_name = "chat_generation_supervisor")
    if run["cancelRequested"] and run["requestPayload"].get("research_handoff"):
        from routes.research_runs import cancel_bound_research
        cancel_bound_research(request, run)
    return _answer(run)


@router.post("/{run_id}/events")
async def chat_generation_events(
    run_id: str,
    request: Request,
    after: int | None = Query(None, ge = 0, le = _SQLITE_MAX_INTEGER),
    last_event_id: str | None = Header(None, alias = "Last-Event-ID"),
    current_subject: str = Depends(get_current_subject),
):
    _require_run_exists(run_id)
    cursor = _event_cursor(after, last_event_id)
    wait_for_events = db.wait_for_events
    if policy.installation_has_managed_accounts():
        # run_in_executor does not copy ContextVars, unlike asyncio.to_thread.
        wait_for_events = partial(run_as, current_account(), db.wait_for_events)

    # One token per stream so concurrent tabs don't delete each other's heartbeat.
    follower = run_subscribers.new_follower_token()
    follower_account = current_account_id() or ""

    async def stream():
        nonlocal cursor
        loop = asyncio.get_running_loop()
        # A settled, fully replayed run must not hold an event-wait worker.
        opening = await asyncio.to_thread(db.get_run_state, run_id)
        if opening is None:
            return
        if opening["status"] in db.TERMINAL_STATUSES and cursor >= int(opening["lastEventSeq"]):
            return
        while True:
            # Stamp before the wait so a parked approval's ceiling sees this follower immediately.
            run_subscribers.mark_subscriber_seen(run_id, follower, follower_account)
            events = await loop.run_in_executor(
                _EVENT_WAIT_EXECUTOR,
                wait_for_events,
                run_id,
                cursor,
                15,
                True,
            )
            run_json = None
            if any(event["type"] != "chunk" for event in events):
                snapshot, run_json = await asyncio.to_thread(_run_frame, run_id)
            else:
                snapshot = await asyncio.to_thread(db.get_run_state, run_id)
            if snapshot is None:
                return
            for event in events:
                cursor = int(event["seq"])
                event_type = event["type"]
                # Spliced, not re-encoded: bytes must match json.dumps of the event dict, same key order.
                encoded = (
                    f'{{"seq":{cursor},"type":{_encode_json(event_type)},'
                    f'"payload":{event["payloadJson"]},"createdAt":{int(event["createdAt"])}'
                )
                if event_type != "chunk":
                    encoded += f',"run":{run_json}'
                yield f"id: {cursor}\nevent: {event_type}\ndata: {encoded}}}\n\n"
            if snapshot["status"] in db.TERMINAL_STATUSES and cursor >= int(
                snapshot["lastEventSeq"]
            ):
                return
            if await request.is_disconnected():
                return
            if not events:
                # Stamp reveals a wedged run; SSE comment framing keeps the producer's SSEDecoder ignoring it.
                yield f": keep-alive {int(snapshot['updatedAt'])}\n\n"

    async def stream_while_attended():
        """A cleanly closed tab stops counting as attended at once."""
        try:
            async for frame in stream():
                yield frame
        finally:
            run_subscribers.subscriber_departed(run_id, follower, follower_account)

    return StreamingResponse(
        stream_while_attended(),
        media_type = "text/event-stream",
        headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
