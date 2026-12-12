# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""One in-process model turn with Studio's tool loop, collected into savable message parts.

Built on the same machinery scheduled tasks use (`core.scheduled_tasks.scheduler`): a synthetic
request into `produce_openai_chat_completions`, its SSE stream collected by `_ToolSteps`. Claw turns
choose their own messages and tools and never swap the loaded local model.
"""

from __future__ import annotations

import asyncio
import json
import threading
from dataclasses import dataclass, field
from typing import Any, Optional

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

    @property
    def transient(self) -> bool:
        return self.code in TRANSIENT_CODES


@dataclass
class TurnResult:
    content: str
    reasoning: str
    model: Optional[str]
    checkpoint: Optional[str]
    gguf_variant: Optional[str]
    provider: Optional[dict]
    steps: list[dict]
    reasoning_durations: list[int]
    replay: dict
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
    private_attrs: Optional[dict] = None,
    sampling: Optional[dict] = None,
    claw_context: Any = None,
) -> TurnResult:
    """Run one completion (with Studio's tool loop) to the end and collect it; raises TurnFailed."""
    from fastapi import HTTPException
    from fastapi.responses import StreamingResponse

    from core.inference.gpu_arbiter import GpuBusyForAnotherAccountError
    from core.inference.llama_keepwarm import (
        InferenceActivityReservation,
        end_in_process_request,
        unattended_activity,
    )
    from core.scheduled_tasks.scheduler import (
        _collected_reply,
        _producer_request,
        _serving_checkpoint,
        _stamping_progress,
        _ToolSteps,
    )
    from models.inference import ChatCompletionRequest
    from routes.inference import (
        _relay_split_thinking,
        _responses_should_parse_think_markers,
        get_llama_cpp_backend,
        produce_openai_chat_completions,
    )
    from core.claw.store import now_ms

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
    steps = _ToolSteps()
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

            async def produce() -> Any:
                reply = None
                try:
                    reply = await produce_openai_chat_completions(
                        payload, request, owner_subject, cancel_on_disconnect = False
                    )
                    if isinstance(reply, StreamingResponse):
                        reply.body_iterator = _stamping_progress(
                            reply.body_iterator,
                            stamp_progress,
                            serving if provider is None else None,
                        )
                        reply.body_iterator = _relay_split_thinking(
                            reply.body_iterator,
                            payload.stop,
                            parse_thinking = (
                                payload.enable_thinking is not False
                                if provider is not None
                                else _responses_should_parse_think_markers(
                                    payload, get_llama_cpp_backend()
                                )
                            ),
                        )
                        cancelled = cancel_event.is_set()
                        reply = await _collected_reply(reply, payload.model, steps)
                        serving["failed"] = not cancelled and int(reply.status_code) >= 400
                    if provider is None:
                        serving.update(_serving_checkpoint())
                    return reply
                finally:
                    end_in_process_request(
                        request.scope,
                        answered = reply is not None
                        and int(getattr(reply, "status_code", 200)) < 400,
                    )

            from core.claw import tools as claw_tools

            # The task copies the context it is created in: only this request offers and runs
            # the claw's tools.
            token = claw_tools.activate(claw_context)
            try:
                producer = asyncio.ensure_future(produce())
            finally:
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
    """Message parts and metadata in the shape Studio's chat UI renders (as scheduled tasks save)."""
    from core.scheduled_tasks.scheduler import _search_sources

    model = result.model or ""
    checkpoint = result.checkpoint or model
    answered_at = max(result.finished_at, result.started_at + 1)
    metadata: dict = {
        "claw": source,
        "responseDetails": {
            "modelId": checkpoint,
            "modelLabel": model,
            "responseModelId": model,
            **(
                {
                    "providerId": result.provider["id"],
                    "providerName": result.provider["display_name"],
                    "providerType": result.provider["provider_type"],
                }
                if result.provider
                else {"providerName": "Local model", "providerType": "local"}
            ),
            "startedAt": result.started_at,
            "finishedAt": answered_at,
            "durationMs": answered_at - result.started_at,
            "toolCalls": result.tool_names,
        },
    }
    parts: list[dict] = []
    if result.reasoning.strip():
        parts.append({"type": "reasoning", "text": result.reasoning})
    if result.reasoning_durations:
        metadata.update(
            reasoningDuration = sum(result.reasoning_durations),
            reasoningDurations = result.reasoning_durations,
        )
    metadata.update(result.replay)
    parts.extend(result.steps)
    if result.content.strip() or not result.steps:
        parts.append({"type": "text", "text": result.content})
    parts.extend(_search_sources(result.steps))
    return parts, metadata
