# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""One in-process model turn with Studio's tool loop, collected into savable message parts.

Built on the scheduled-task runner (`core.scheduled_tasks.scheduler`): the same in-process request
into Studio's chat route, collected and saved the same way. Claw turns choose their own messages
and tools and never swap the loaded local model.
"""

from __future__ import annotations

import asyncio
import json
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from core.scheduled_tasks.scheduler import Answer
from loggers import get_logger

logger = get_logger(__name__)

# No streamed progress for this long fails the turn, as scheduled tasks do.
_PROGRESS_TIMEOUT_S = 20 * 60
_CANCEL_GRACE_S = 10.0

# Codes worth retrying after a pause: the model is loading, briefly gone, or the server restarted.
TRANSIENT_CODES = frozenset({"no_model", "model_not_loaded", "connection", "busy"})


class TurnFailed(Exception):
    def __init__(
        self,
        code: Optional[str],
        message: str = "",
    ):
        super().__init__(message or code or "failed")
        self.code = code or "failed"
        self.message = message or code or "failed"
        # Message parts the turn produced before it failed (what a stopped reply keeps).
        self.partial: list[dict] = []

    @property
    def transient(self) -> bool:
        return self.code in TRANSIENT_CODES


@dataclass
class TurnResult(Answer):
    usage: dict = field(default_factory = dict)
    started_at: int = 0
    finished_at: int = 0
    finish_reason: Optional[str] = None

    @property
    def tool_names(self) -> list[str]:
        return [part.get("toolName", "") for part in self.steps if part.get("type") == "tool-call"]


def _classify_http_error(detail: Any) -> TurnFailed:
    from core.scheduled_tasks.scheduler import _error_text

    text = _error_text(detail)
    lowered = text.lower()
    if "selected mcp servers" in lowered:
        return TurnFailed("mcp_unavailable", text)
    if "not_loaded" in lowered or "no model" in lowered or "not loaded" in lowered:
        return TurnFailed("no_model", text)
    if "loading" in lowered:
        return TurnFailed("no_model", text)
    if "busy" in lowered or "admission" in lowered or "queue" in lowered:
        return TurnFailed("busy", text)
    if "connection" in lowered or "unreachable" in lowered or "503" in lowered:
        return TurnFailed("connection", text)
    return TurnFailed("failed", text)


def chat_sampling(thread_id: str, model: Optional[str]) -> dict:
    """The sampling fields Studio's Chat would send for this thread and model, read the way
    scheduled tasks read them (saved defaults, per-model settings, the thread's own)."""
    from core.scheduled_tasks.scheduler import _chat_checkpoint, _chat_sampling, _chat_settings
    try:
        settings = _chat_settings({"threadId": thread_id}, model or _chat_checkpoint(None))
        return _chat_sampling(settings)
    except Exception:
        logger.exception("claw: could not read the Chat settings")
        return {}


def _task_cancelling() -> bool:
    """Whether the running asyncio task itself is being cancelled (not just a request's event)."""
    task = asyncio.current_task()
    cancelling = getattr(task, "cancelling", None) if task is not None else None
    return bool(cancelling()) if cancelling is not None else False


def model_fields(model: Optional[str]) -> tuple[dict, Optional[dict]]:
    """Request fields that route to `model` without loading anything: the loaded local model, or a
    saved connection. A local model that is not loaded is refused."""
    from core.scheduled_tasks.scheduler import RunFailed, _model_fields

    if not model:
        return {}, None
    try:
        fields, provider, needs_load = _model_fields(model, False)
    except RunFailed as exc:
        raise TurnFailed(exc.code or "model_not_loaded", str(exc)) from None
    if needs_load:
        raise TurnFailed("model_not_loaded", f"{model} is not loaded.")
    return fields, provider


async def run_turn(
    app: Any,
    *,
    run_id: str,
    owner_subject: str,
    messages: list[dict],
    tool_fields: dict,
    model: Optional[str],
    timezone: str,
    cancel_event: threading.Event,
    timeout_s: Optional[float],
    extra_fields: Optional[dict] = None,
    sampling: Optional[dict] = None,
    claw_context: Any = None,
    on_text: Optional[Callable[[str], None]] = None,
    on_event: Optional[Callable[[dict], None]] = None,
    confirmation_rule: Optional[Callable[[str, Any], Optional[bool]]] = None,
    private_attrs: Optional[dict] = None,
) -> TurnResult:
    """Run one completion (with Studio's tool loop) to the end and collect it; raises TurnFailed,
    with the parts produced so far on `partial`. on_text gets each text the model finished before
    a tool call, as soon as it moves on; on_event every stream event (the frames Studio's chat
    renders). confirmation_rule decides which tool calls ask for approval (see
    state.tool_policy.confirmation_override); private_attrs are set on the validated request, as
    scheduled tasks pass their MCP server scope."""
    collected: list = []
    try:
        return await _run_turn(
            app,
            run_id = run_id,
            owner_subject = owner_subject,
            messages = messages,
            tool_fields = tool_fields,
            model = model,
            timezone = timezone,
            cancel_event = cancel_event,
            timeout_s = timeout_s,
            extra_fields = extra_fields,
            sampling = sampling,
            claw_context = claw_context,
            on_text = on_text,
            on_event = on_event,
            confirmation_rule = confirmation_rule,
            private_attrs = private_attrs,
            collected = collected,
        )
    except TurnFailed as failure:
        if collected:
            failure.partial = _partial_parts(collected[0])
        raise


def _partial_parts(steps: Any) -> list[dict]:
    """What a cut-off turn showed: its finished parts, then the reasoning and text in progress."""
    parts = list(steps.parts)
    if steps.reasoning.strip():
        parts.append({"type": "reasoning", "text": steps.reasoning})
    if steps.text.strip():
        parts.append({"type": "text", "text": steps.text})
    return parts


async def _run_turn(
    app: Any,
    *,
    run_id: str,
    owner_subject: str,
    messages: list[dict],
    tool_fields: dict,
    model: Optional[str],
    timezone: str,
    cancel_event: threading.Event,
    timeout_s: Optional[float],
    extra_fields: Optional[dict],
    sampling: Optional[dict],
    claw_context: Any,
    on_text: Optional[Callable[[str], None]],
    on_event: Optional[Callable[[dict], None]],
    confirmation_rule: Optional[Callable[[str, Any], Optional[bool]]],
    private_attrs: Optional[dict],
    collected: list,
) -> TurnResult:
    from fastapi import HTTPException

    from core.claw import tools as claw_tools
    from core.claw.store import now_ms
    from core.inference.gpu_arbiter import GpuBusyForAnotherAccountError
    from core.inference.llama_keepwarm import (
        InferenceActivityReservation,
        end_in_process_request,
        unattended_activity,
    )
    from core.scheduled_tasks.scheduler import _producer_request, _ToolSteps, produce_collected
    from models.inference import ChatCompletionRequest
    from state.tool_policy import confirmation_override

    started_at = now_ms()
    fields, provider = model_fields(model)
    loop = asyncio.get_running_loop()
    # No wall-clock limit unless asked for; a stalled stream fails after _PROGRESS_TIMEOUT_S.
    deadline = loop.time() + max(5.0, timeout_s) if timeout_s else float("inf")
    progressed_at = loop.time()

    def stamp_progress() -> None:
        nonlocal progressed_at
        progressed_at = loop.time()

    def time_left() -> float:
        return max(0.0, min(progressed_at + _PROGRESS_TIMEOUT_S, deadline) - loop.time())

    request = _producer_request(app, run_id, cancel_event, timezone, loaded_only = True)
    if tool_fields.get("tool_choice") != "none":
        # Tool events reach the collector only with UI frames on.
        request.state.ui_stream_events = True
    payload = ChatCompletionRequest.model_validate(
        {
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
            "cancel_id": run_id,
            **tool_fields,
            **fields,
            # The owner's saved Chat sampling settings, as scheduled tasks apply them (local only).
            **((sampling or {}) if provider is None else {}),
            **(extra_fields or {}),
        }
    )
    for name, value in (private_attrs or {}).items():
        setattr(payload, name, value)

    serving: dict = {}
    steps = _ToolSteps(on_text, on_event)
    collected.append(steps)
    producer: Optional[asyncio.Future] = None
    response = None
    with unattended_activity():
        activity = InferenceActivityReservation()
        activity.reserve()
        try:
            try:
                await asyncio.wait_for(activity.start(cancel_event), timeout = time_left())
            except asyncio.TimeoutError:
                raise TurnFailed("timeout", "The model stayed busy for too long.") from None
            except asyncio.CancelledError:
                # Studio's gate raises CancelledError for a set cancel event; only a cancellation
                # of this task itself (shutdown) may propagate as one.
                if _task_cancelling():
                    raise
                raise TurnFailed("cancelled") from None
            stamp_progress()
            if cancel_event.is_set():
                raise TurnFailed("cancelled")

            # The task copies the context it is created in: only this request offers and runs
            # the claw's tools.
            token = claw_tools.activate(claw_context)
            rule = confirmation_override.set(confirmation_rule)
            try:
                producer = asyncio.ensure_future(
                    produce_collected(
                        payload,
                        request,
                        owner_subject,
                        cancel_event,
                        provider,
                        stamp_progress,
                        serving,
                        steps,
                    )
                )
            finally:
                confirmation_override.reset(rule)
                claw_tools.deactivate(token)
            while not (await asyncio.wait({producer}, timeout = max(0.05, time_left())))[0]:
                if not time_left():
                    raise TurnFailed(
                        "timeout",
                        f"No answer within {int(timeout_s)} s."
                        if timeout_s and loop.time() >= deadline
                        else "The model stopped making progress.",
                    )
            try:
                response = producer.result()
            except asyncio.CancelledError:
                if _task_cancelling():
                    raise
                raise TurnFailed("cancelled") from None
            except HTTPException as exc:
                raise _classify_http_error(exc.detail) from None
            except GpuBusyForAnotherAccountError:
                raise TurnFailed("busy", "The GPU is busy with another account.") from None
            except (ConnectionError, OSError) as exc:
                raise TurnFailed("connection", str(exc)) from None
        finally:
            if producer is not None and not producer.done():
                cancel_event.set()
                producer.cancel()
                await asyncio.wait({producer}, timeout = _CANCEL_GRACE_S)

            def release(*_: Any) -> None:
                activity.finish(request.scope)
                if producer is None:
                    end_in_process_request(request.scope, answered = False)

            if producer is not None and not producer.done():
                producer.add_done_callback(release)
            else:
                release()
    if cancel_event.is_set() and not serving.get("failed"):
        raise TurnFailed("cancelled")
    body = getattr(response, "body", None)
    if body is None:
        raise TurnFailed("empty", "The model did not return a reply.")
    data = json.loads(bytes(body))
    if int(getattr(response, "status_code", 200)) >= 400:
        raise _classify_http_error(data)
    choices = data.get("choices") or [{}]
    message = choices[0].get("message") or {}
    content = steps.text if steps.parts else message.get("content") or ""
    if steps.parts:
        steps.flush_reasoning()
    return TurnResult(
        content = content,
        reasoning = "" if steps.parts else message.get("reasoning_content") or "",
        model = serving.get("model") or data.get("model") or None,
        checkpoint = serving.get("checkpoint"),
        gguf_variant = serving.get("gguf_variant"),
        provider = provider,
        steps = steps.parts,
        reasoning_durations = steps.reasoning_durations,
        replay = steps.replay,
        usage = data.get("usage") or {},
        started_at = started_at,
        finished_at = now_ms(),
        finish_reason = choices[0].get("finish_reason"),
    )


def answer_parts(result: TurnResult, source: dict) -> tuple[list[dict], dict]:
    """Message parts and metadata in the shape Studio's chat renders, as scheduled tasks save them."""
    from core.scheduled_tasks.scheduler import answer_parts as studio_answer_parts

    model = result.model or ""
    answered_at = max(result.finished_at, result.started_at + 1)
    return studio_answer_parts(
        result, {"claw": source}, result.checkpoint or model, model, result.started_at, answered_at
    )
