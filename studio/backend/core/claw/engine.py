# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import json
import re
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from core.scheduled_tasks.scheduler import Answer
from loggers import get_logger

logger = get_logger(__name__)

_RATE_LIMITED = re.compile(r"rate.?limit|too many requests|\b429\b|overloaded|quota", re.IGNORECASE)
_PROGRESS_TIMEOUT_S = 20 * 60
_CANCEL_GRACE_S = 10.0
_CANCEL_POLL_S = 0.2

TRANSIENT_CODES = frozenset({"no_model", "model_not_loaded", "connection", "busy", "rate_limited"})


class TurnFailed(Exception):
    def __init__(
        self,
        code: Optional[str],
        message: str = "",
    ):
        super().__init__(message or code or "failed")
        self.code = code or "failed"
        self.message = message or code or "failed"
        self.partial: list[dict] = []
        self.waited = False

    @property
    def transient(self) -> bool:
        return self.code in TRANSIENT_CODES and not self.waited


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
    from core.inference.usage_cap import REACHED
    from core.scheduled_tasks.scheduler import _error_text

    text = _error_text(detail)
    if REACHED in str(detail):
        return TurnFailed("token_limit", text)
    lowered = text.lower()
    if "selected mcp servers" in lowered:
        return TurnFailed("mcp_unavailable", text)
    if "not_loaded" in lowered or "no model" in lowered or "not loaded" in lowered:
        return TurnFailed("no_model", text)
    if "loading" in lowered:
        return TurnFailed("no_model", text)
    if _RATE_LIMITED.search(text):
        return TurnFailed("rate_limited", text)
    if "busy" in lowered or "admission" in lowered or "queue" in lowered:
        return TurnFailed("busy", text)
    if "connection" in lowered or "unreachable" in lowered or "503" in lowered:
        return TurnFailed("connection", text)
    return TurnFailed("failed", text)


_CONNECTION_SAMPLING = ("temperature", "top_p", "presence_penalty", "max_tokens")


def chat_sampling(thread_id: str, model: Optional[str]) -> dict:
    from core.claw.models import is_connection
    from core.scheduled_tasks.scheduler import _chat_checkpoint, _chat_sampling, _chat_settings
    try:
        settings = _chat_settings({"threadId": thread_id}, model or _chat_checkpoint(None))
        fields = _chat_sampling(settings)
        if settings.get("seed") is not None:
            fields["seed"] = settings["seed"]
        if (settings.get("maxTokens") or 0) >= 1:
            fields["max_tokens"] = int(settings["maxTokens"])
        if is_connection(model):
            fields = {key: fields[key] for key in _CONNECTION_SAMPLING if key in fields}
        return fields
    except Exception:
        logger.exception("claw: could not read the Chat settings")
        return {}


def _skill_card(event: dict) -> Optional[dict]:
    from core.claw.prompt import SKILL_CARD

    if event.get("type") != "skill_load" or event.get("status") not in ("loaded", "unavailable"):
        return None
    args = {"name": event.get("name"), "resource": "SKILL.md", "_studio_skill_load": True}
    return {
        "type": "tool-call",
        "toolCallId": str(event.get("load_id")),
        "toolName": SKILL_CARD,
        "args": args,
        "argsText": json.dumps(args),
        "result": event.get("detail") or "",
    }


def _task_cancelling() -> bool:
    task = asyncio.current_task()
    cancelling = getattr(task, "cancelling", None) if task is not None else None
    return bool(cancelling()) if cancelling is not None else False


def model_fields(model: Optional[str]) -> tuple[dict, Optional[dict]]:
    from core.scheduled_tasks.scheduler import RunFailed, _model_fields

    if not model:
        return {}, None
    try:
        fields, provider, needs_load = _model_fields(model, False)
    except RunFailed as exc:
        if exc.code == "connection_unavailable":
            from core.claw.models import connection_problem
            raise TurnFailed(exc.code, connection_problem(model) or str(exc)) from None
        raise TurnFailed(exc.code or "model_not_loaded", str(exc)) from None
    if needs_load:
        raise TurnFailed("model_not_loaded", f"{model} is not loaded.")
    if provider is None:
        from core.scheduled_tasks.scheduler import _primary_serves
        from routes.inference import _loaded_identity_satisfies
        if _primary_serves(model) and not _loaded_identity_satisfies(model):
            # A local file is loaded under its folder's name, which a request for the loaded model refuses.
            return {}, None
    return fields, provider


def connection_compaction(config: dict, model: str) -> dict:
    from core.inference.context_window import prompt_trigger
    from routes.providers import cached_catalog_chat_context

    window = cached_catalog_chat_context(config["provider_type"], model)
    percent = (config.get("auto_compact_percent_by_model") or {}).get(
        model, config.get("auto_compact_percent")
    )
    tokens = config.get("auto_compact_tokens")
    fields: dict = {"context_window": window} if window else {}
    if percent is not None:
        fields["compaction_percent"] = percent
        if window:
            fields.update(
                compaction_threshold = prompt_trigger(window, percent), compaction_uncapped = True
            )
    elif tokens is not None:
        fields.update(compaction_threshold = min(tokens, window or tokens), compaction_uncapped = True)
    elif window:
        fields["compaction_threshold"] = min(2_000_000, int(window * 0.75))
    if config.get("compaction_mode") in ("rolling", "checkpoint"):
        fields["compaction_mode"] = config["compaction_mode"]
    return fields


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
    effort: Optional[str] = None,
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
    from core.scheduled_tasks.scheduler import (
        _producer_request,
        _reasoning_fields,
        _ToolSteps,
        produce_collected,
    )
    from core.inference.hosted_images import parse_generator
    from models.inference import ChatCompletionRequest
    from state.tool_policy import confirmation_override

    started_at = now_ms()
    fields, provider = model_fields(model)
    loop = asyncio.get_running_loop()
    deadline = loop.time() + max(5.0, timeout_s) if timeout_s else float("inf")
    progressed_at = loop.time()

    def stamp_progress() -> None:
        nonlocal progressed_at
        progressed_at = loop.time()

    cancel_event.renew_lease = stamp_progress

    def time_left() -> float:
        return max(0.0, min(progressed_at + _PROGRESS_TIMEOUT_S, deadline) - loop.time())

    if provider is not None and parse_generator(tool_fields.get("image_generator")) is None:
        tool_fields = {k: v for k, v in tool_fields.items() if k != "image_generator"}
    sampling = dict(sampling or {})
    # Set by the chat route once it knows the serving model, as for scheduled tasks.
    seed = sampling.pop("seed", None)
    request = _producer_request(app, run_id, cancel_event, timezone, loaded_only = True)
    if tool_fields.get("tool_choice") != "none":
        request.state.ui_stream_events = True
    payload = ChatCompletionRequest.model_validate(
        {
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
            "cancel_id": run_id,
            **tool_fields,
            **fields,
            **sampling,
            **(_reasoning_fields(effort, True) if provider is not None else {}),
            **(extra_fields or {}),
            **(
                connection_compaction(provider, fields["external_model"])
                if provider is not None
                else {}
            ),
        }
    )
    if provider is None:
        payload._scheduled_reasoning_effort = effort
        payload._scheduled_seed = seed
    for name, value in (private_attrs or {}).items():
        setattr(payload, name, value)

    serving: dict = {}

    def seen(event: dict) -> None:
        card = _skill_card(event)
        if card is not None:
            steps.parts.append(card)
        if on_event is not None:
            on_event(event)

    steps = _ToolSteps(on_text, seen)
    if claw_context is not None:
        claw_context.live = steps
    producer: Optional[asyncio.Future] = None
    response = None
    try:
        with unattended_activity():
            activity = InferenceActivityReservation()
            activity.reserve()
            try:
                try:
                    await asyncio.wait_for(activity.start(cancel_event), timeout = time_left())
                except asyncio.TimeoutError:
                    raise TurnFailed("timeout", "The model stayed busy for too long.") from None
                except asyncio.CancelledError:
                    # Only a cancellation of this task itself (shutdown) may propagate.
                    if _task_cancelling():
                        raise
                    raise TurnFailed("cancelled") from None
                stamp_progress()
                if cancel_event.is_set():
                    raise TurnFailed("cancelled")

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
                # On a connection only the tool loop polls the event.
                poll_s = _CANCEL_POLL_S if provider is not None else float("inf")
                while not (
                    await asyncio.wait({producer}, timeout = min(poll_s, max(0.05, time_left())))
                )[0]:
                    if provider is not None and cancel_event.is_set():
                        raise TurnFailed("cancelled")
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
    except TurnFailed as failure:
        name = (provider or {}).get("display_name")
        if name and failure.code == "connection":
            failure.message = (
                f"The connection {name} did not answer ({failure.message.rstrip('.')})"
            )
        failure.partial = partial_parts(steps)
        raise


def partial_parts(steps: Any) -> list[dict]:
    parts = list(steps.parts)
    if steps.reasoning.strip():
        parts.append({"type": "reasoning", "text": steps.reasoning})
    if steps.text.strip():
        parts.append({"type": "text", "text": steps.text})
    return parts


def answer_parts(result: TurnResult, source: dict) -> tuple[list[dict], dict]:
    from core.scheduled_tasks.scheduler import answer_parts as studio_answer_parts

    model = result.model or ""
    answered_at = max(result.finished_at, result.started_at + 1)
    return studio_answer_parts(
        result, {"claw": source}, result.checkpoint or model, model, result.started_at, answered_at
    )
