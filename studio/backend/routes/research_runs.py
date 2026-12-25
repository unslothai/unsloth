# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Authenticated durable inline Deep Research API."""

from __future__ import annotations

from utils.account_context import current_account, current_account_id, run_as
import asyncio
import json
import re
import sqlite3
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator

from auth.authentication import get_current_subject
from core.inference.message_content import message_text_with_pastes
from core.inference.web_access_policy import normalize_website_policy
from storage import research_runs_db as db
from core.inference.providers import answers_decisions_only, provider_runs_local_tools
from core.inference.remote_unsloth import tools_only_there_refusal
from models.providers import MAX_JSON_SAFE_INTEGER
from state import run_subscribers, unattended_runs
from state.tool_policy import get_tool_policy, tools_off_message
from hub.services.models import account_access
from storage import mcp_servers_db, providers_db
from storage.studio_db import get_chat_message, get_chat_thread, upsert_chat_message
from utils.current_date_prompt_settings import current_date_prompt_line

router = APIRouter()
_SENSITIVE_KEY_EXACT = {
    "authorization",
    "password",
    "secret",
    "token",
    "apikey",
    "credential",
    "credentials",
}
_SENSITIVE_KEY_SUFFIXES = (
    "apikey",
    "accesskey",
    "accesstoken",
    "authtoken",
    "bearertoken",
    "clientsecret",
    "privatekey",
    "refreshtoken",
    "sessiontoken",
)
_MAX_PLAN_STEPS = 30
# 0 means unlimited; a one-year finite ceiling keeps 400 errors readable.
_MIN_FINITE_MODEL_TIMEOUT_SECONDS = 10
_MAX_FINITE_MODEL_TIMEOUT_SECONDS = 365 * 24 * 3600
_DELTA_ONLY_EVENTS = {
    "reasoning.updated",
    "report.updated",
    "phase.progress",
    "phase.started",
    "phase.ended",
}
_TERMINAL_EVENTS = {"run.completed", "run.failed", "run.cancelled"}
# blocking event waits use a dedicated executor so open streams cannot exhaust the default.
_EVENT_WAIT_EXECUTOR = ThreadPoolExecutor(max_workers = 32, thread_name_prefix = "research-events")


class ResearchMcpSource(BaseModel):
    model_config = ConfigDict(extra = "forbid")
    serverId: str = Field(min_length = 1, max_length = 200)
    tool: str = Field(min_length = 1, max_length = 500)


class CreateResearchRun(BaseModel):
    model_config = ConfigDict(extra = "forbid")
    threadId: str
    userMessageId: str
    assistantMessageId: str | None = Field(
        default = None,
        validation_alias = AliasChoices("unstable_assistantMessageId", "assistantMessageId"),
    )
    inferenceRequest: dict[str, Any] = Field(default_factory = dict)
    ragScope: dict[str, Any] | None = None
    mcpSources: list[ResearchMcpSource] = Field(default_factory = list, max_length = 20)
    budgets: dict[str, int] | None = None
    websitePolicy: dict[str, list[str]] | None = None
    # An assistant's prompt joins several fields of up to 200,000 characters each.
    instructions: str | None = Field(default = None, max_length = 1_000_000)
    question: str | None = Field(default = None, max_length = 2000)
    recoveredGenerationId: str | None = None
    # The owner's "stop when I close the tab": cancel the run once no tab has followed it for a
    # while (state/unattended_runs.py). Stored in the config, so a retry and a restart keep it.
    stopWhenUnattended: bool = False

    @field_validator("budgets", mode = "before")
    @classmethod
    def _reject_boolean_budgets(cls, value: Any) -> Any:
        # reject bool before int coercion turns False into 0 and silently disables the deadline.
        if isinstance(value, dict):
            for key, item in value.items():
                if isinstance(item, bool):
                    raise ValueError(f"{key} must be an integer, not a boolean")
        return value


class ResearchPlanStep(BaseModel):
    model_config = ConfigDict(extra = "forbid")
    title: str = Field(min_length = 1, max_length = 200)
    query: str = Field(min_length = 1, max_length = 500)


class ResearchPlan(BaseModel):
    model_config = ConfigDict(extra = "forbid")
    title: str = Field(min_length = 1, max_length = 200)
    steps: list[ResearchPlanStep] = Field(min_length = 1, max_length = _MAX_PLAN_STEPS)


class UpdatePlan(BaseModel):
    model_config = ConfigDict(extra = "forbid")
    plan: ResearchPlan
    expectedRevision: int = Field(ge = 0)


class ApprovePlan(BaseModel):
    model_config = ConfigDict(extra = "forbid")
    planRevision: int = Field(ge = 1)
    planHash: str = Field(min_length = 64, max_length = 64)


class RetryResearchRun(BaseModel):
    # Extra fields are ignored, not refused: a newer client must never lose Retry on an older server.
    budgets: dict[str, int] | None = None
    websitePolicy: dict[str, list[str]] | None = None
    inferenceRequest: dict[str, Any] | None = None

    @field_validator("budgets", mode = "before")
    @classmethod
    def _reject_boolean_budgets(cls, value: Any) -> Any:
        if isinstance(value, dict) and isinstance(value.get("modelTimeoutSeconds"), bool):
            raise ValueError("modelTimeoutSeconds must be an integer, not a boolean")
        return value


def _require_run(run_id: str) -> dict:
    run = db.get_run(run_id)
    if run is None:
        raise HTTPException(status_code = 404, detail = "Research run not found")
    return run


def _require_tools_enabled() -> None:
    """A run searches the web and the knowledge base from the supervisor's task, outside this
    request, so the caller's server-side tool policy is applied before a run is set going."""
    if get_tool_policy() is False:
        raise HTTPException(status_code = 403, detail = tools_off_message())


def _sync_assistant(run: dict, text: str | None = None) -> None:
    message_id = db.discover_and_bind_assistant_message(run["id"])
    if not message_id:
        if run["status"] not in db.TERMINAL_STATUSES:
            return
        fallback_text = (
            text
            or {
                "cancelled": "Research cancelled.",
                "failed": f"Research failed: {run.get('error') or 'Unknown error'}",
                "completed": "Research completed.",
            }[run["status"]]
        )
        message_id, created = db.create_and_bind_terminal_fallback(
            run["id"],
            text = fallback_text,
            status = run["status"],
            expected_attempt = int(run.get("retryCount") or 0),
        )
        if created:
            return
        if not message_id:
            return
    message = get_chat_message(run["threadId"], message_id)
    if message is None:
        return
    content = message.get("content") if isinstance(message.get("content"), list) else []
    if text is not None:
        content = [
            part
            for part in content
            if not (isinstance(part, dict) and part.get("researchRunId") == run["id"])
        ]
        content.append({"type": "text", "text": text, "researchRunId": run["id"]})
    metadata = dict(message.get("metadata") or {})
    metadata.update(
        {
            "researchRunId": run["id"],
            "researchStatus": run["status"],
            "researchPlanRevision": run["planRevision"],
            "serverManaged": True,
        }
    )
    upsert_chat_message(
        {
            **message,
            "content": content,
            "metadata": metadata,
        },
        allow_research_update = True,
        expected_research_run_id = run["id"],
        expected_research_attempt = int(run.get("retryCount") or 0),
    )


def _attendance_id(run_id: str) -> str:
    # Prefixed: chat run ids are the client's, so a bare research id could collide with one.
    return f"research:{run_id}"


def _watch_if_unattended_stop(
    app: Any,
    run: dict,
    *,
    replace: bool = False,
) -> None:
    """Cancel run like the cancel route once unattended; replace drops the watch a previous attempt left."""
    run_id = run["id"]
    if not (run.get("config") or {}).get("stopWhenUnattended"):
        if replace:
            unattended_runs.unwatch(_attendance_id(run_id), current_account_id() or "")
        return
    if run["status"] in db.TERMINAL_STATUSES or run["status"] == "cancelling":
        return
    account = current_account()
    # The watch belongs to this attempt only: a retry or rebind reuses the id and bumps retryCount.
    attempt = int(run.get("retryCount") or 0)

    def settled() -> bool:
        current = run_as(account, db.get_run, run_id)
        return (
            current is None
            or current["status"] in db.TERMINAL_STATUSES
            or current["status"] == "cancelling"
            or int(current.get("retryCount") or 0) != attempt
        )

    async def cancel() -> None:
        try:
            status = await asyncio.to_thread(
                run_as, account, db.request_cancel, run_id, expected_attempt = attempt
            )
        except KeyError:
            return
        if status is None:
            # A newer attempt took the id between this pass's settled() read and now.
            return
        supervisor = getattr(app.state, "research_supervisor", None)
        if supervisor is not None and status == "cancelling":
            run_as(account, supervisor.cancel, run_id)
        current = await asyncio.to_thread(run_as, account, db.get_run, run_id)
        if current is not None:
            await asyncio.to_thread(run_as, account, _sync_assistant, current)

    unattended_runs.watch(
        _attendance_id(run_id),
        current_account_id() or "",
        settled = settled,
        cancel = cancel,
        replace = replace,
    )


def rearm_unattended_research_runs(app: Any) -> None:
    """Re-watch unsettled stop-when-unattended runs; waiting for a tab to reattach would let them finish."""
    from core.training.account_jobs import job_accounts
    for account in job_accounts():
        for run in run_as(account, db.list_all_active):
            run_as(account, _watch_if_unattended_stop, app, run)


def _is_sensitive_key(key: object) -> bool:
    # Match after stripping separators/case so openaiApiKey, access_token, clientSecret all hit.
    normalized = re.sub(r"[^a-z0-9]", "", str(key).casefold())
    return normalized in _SENSITIVE_KEY_EXACT or normalized.endswith(_SENSITIVE_KEY_SUFFIXES)


def _contains_sensitive_key(value: object) -> bool:
    """Recursively checks nested keys for sensitive names, so credentials cannot be stored in a run."""
    if isinstance(value, dict):
        return any(
            _is_sensitive_key(key) or _contains_sensitive_key(item) for key, item in value.items()
        )
    if isinstance(value, (list, tuple)):
        return any(_contains_sensitive_key(item) for item in value)
    return False


def _refuse_claude_agent_via_api_key(http_request: Request | None, provider_type: Any) -> None:
    if provider_type != "claude_agent" or http_request is None:
        return
    from routes.inference import _request_has_api_key
    if _request_has_api_key(http_request):
        raise HTTPException(
            status_code = 403,
            detail = "Claude Agent is available only to the installation owner in the Studio UI.",
        )


def _run_inference(run: dict) -> dict:
    return (run.get("config") or {}).get("inferenceRequest") or {}


def _run_provider_type(run: dict) -> Any:
    return _run_inference(run).get("providerType")


def _refuse_tools_only_on_peer(provider: dict | None) -> None:
    if providers_db.runs_tools_only_on_peer(provider):
        raise HTTPException(
            status_code = 400,
            detail = tools_only_there_refusal(
                provider["display_name"],
                "Deep research runs on this computer. Pick another model for it.",
            ),
        )


def _refuse_run_tools_only_on_peer(run: dict) -> None:
    provider_id = _run_inference(run).get("providerId")
    if provider_id:
        _refuse_tools_only_on_peer(providers_db.get_provider(provider_id))


def _sanitize_inference_request(
    raw: dict[str, Any],
    thread: dict,
    http_request: Request = None,
) -> dict:
    request = dict(raw)
    if _contains_sensitive_key(request):
        raise HTTPException(status_code = 400, detail = "Inference credentials cannot be persisted")
    if any(key in request for key in ("baseUrl", "endpoint", "provider", "tools", "enabledTools")):
        raise HTTPException(
            status_code = 400,
            detail = "Research inference routing cannot override endpoints or tool catalogs",
        )
    allowed = {
        "model",
        "providerId",
        "providerType",
        "externalModel",
        "temperature",
        "topP",
        "maxTokens",
        "maxOutputTokens",
        "maxOutputTokensFromSavedCap",
        "maxOutputTokensPublished",
        "enableThinking",
        "reasoningEffort",
        "supportsReasoning",
        "supportsReasoningOff",
    }
    unknown = set(request) - allowed
    if unknown:
        raise HTTPException(
            status_code = 400,
            detail = f"Unsupported inferenceRequest fields: {', '.join(sorted(unknown))}",
        )
    provider_type = request.get("providerType")
    provider_id = request.get("providerId")
    external_model = request.get("externalModel")
    external_requested = any(
        value is not None for value in (provider_type, provider_id, external_model)
    )
    if external_requested:
        # Saved connection required: an inline key would be persisted with the durable run.
        if (
            not provider_runs_local_tools(provider_type)
            or not isinstance(provider_id, str)
            or not provider_id.strip()
            or not isinstance(external_model, str)
            or not external_model.strip()
        ):
            raise HTTPException(
                status_code = 400,
                detail = "Durable research requires a saved connection whose provider supports Unsloth tools",
            )
        provider = providers_db.get_provider(provider_id)
        if provider is None:
            raise HTTPException(status_code = 404, detail = "Provider config not found")
        account_access.require_connection_model_allowed(provider, external_model)
        _refuse_tools_only_on_peer(provider)
        # The saved row is the source of truth for routing, so validate against it rather than the type the client
        # sent: a self-hosted connection is stored under the backend "openai" type but surfaced as "custom" / "vllm" /
        # "ollama" / "llama_cpp", so comparing the two for equality 400s exactly the connections this path serves.
        saved_provider_type = provider["provider_type"]
        if (
            not provider_runs_local_tools(saved_provider_type)
            or not provider["is_enabled"]
            or answers_decisions_only(saved_provider_type, provider.get("api_type"))
        ):
            raise HTTPException(
                status_code = 400,
                detail = "Durable research requires an enabled connection whose provider supports Unsloth tools",
            )
        _refuse_claude_agent_via_api_key(http_request, saved_provider_type)
        request["providerType"] = saved_provider_type

    # "model" is stringified, so a nested dict would evade the sensitive-key scan.
    if any(isinstance(value, (dict, list, tuple)) for value in request.values()):
        raise HTTPException(status_code = 400, detail = "Invalid inferenceRequest value")
    model = str(request.get("model") or thread.get("modelId") or "").strip()
    if not model:
        raise HTTPException(status_code = 400, detail = "A selected local model is required")
    request["model"] = model
    try:
        if "temperature" in request:
            request["temperature"] = float(request["temperature"])
            if not 0 <= request["temperature"] <= 2:
                raise ValueError
        if "topP" in request:
            request["topP"] = float(request["topP"])
            if not 0 < request["topP"] <= 1:
                raise ValueError
        if "maxTokens" in request:
            request["maxTokens"] = int(request["maxTokens"])
            if not 1 <= request["maxTokens"] <= 8192:
                raise ValueError
        if "maxOutputTokens" in request:
            # Strict: bool is an int subclass and int() can truncate or raise OverflowError.
            budget = request["maxOutputTokens"]
            if isinstance(budget, bool) or not isinstance(budget, int):
                raise ValueError
            if not 1 <= budget <= MAX_JSON_SAFE_INTEGER:
                raise ValueError
        if "maxOutputTokensFromSavedCap" in request and not isinstance(
            request["maxOutputTokensFromSavedCap"], bool
        ):
            raise ValueError
        for flag in ("supportsReasoning", "supportsReasoningOff"):
            if flag in request and not isinstance(request[flag], bool):
                raise ValueError
        if "maxOutputTokensPublished" in request:
            published = request["maxOutputTokensPublished"]
            if isinstance(published, bool) or not isinstance(published, int):
                raise ValueError
            if not 1 <= published <= MAX_JSON_SAFE_INTEGER:
                raise ValueError
        if "enableThinking" in request and not isinstance(request["enableThinking"], bool):
            raise ValueError
        if "reasoningEffort" in request:
            request["reasoningEffort"] = str(request["reasoningEffort"])
            if request["reasoningEffort"] not in {
                "none",
                "minimal",
                "low",
                "medium",
                "high",
                "max",
                "xhigh",
            }:
                raise ValueError
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code = 400, detail = "Invalid inferenceRequest value") from exc
    return request


def _sanitize_config(
    payload: CreateResearchRun,
    thread: dict,
    http_request: Request = None,
) -> dict:
    request = _sanitize_inference_request(payload.inferenceRequest, thread, http_request)
    model = request["model"]
    rag_scope = payload.ragScope
    if rag_scope is not None:
        allowed_rag = {
            "kb_id",
            "thread_id",
            "project_id",
            "default_top_k",
            "mode",
            "autoinject",
            "autoinject_min_score",
            "whole_doc",
        }
        unknown_rag = set(rag_scope) - allowed_rag
        # retrieval requires scalar ragScope fields; containers can evade the sensitive-key scan.
        non_scalar = any(isinstance(value, (dict, list, tuple)) for value in rag_scope.values())
        if unknown_rag or non_scalar or _contains_sensitive_key(rag_scope):
            raise HTTPException(status_code = 400, detail = "Unsupported or sensitive ragScope field")
    mcp_sources = []
    for source in payload.mcpSources:
        server = mcp_servers_db.get_server(source.serverId)
        if server and server.get("is_enabled") and source.model_dump() not in mcp_sources:
            mcp_sources.append(source.model_dump())
    budgets = {
        "maxSteps": 12,
        "maxSources": 40,
        "modelTimeoutSeconds": 0,
        "toolTimeoutSeconds": 120,
        "firstOutputTimeoutSeconds": 120,
    }
    for key, value in (payload.budgets or {}).items():
        if key not in budgets:
            raise HTTPException(status_code = 400, detail = f"Unsupported budget: {key}")
        budgets[key] = int(value)
    limits = {
        "maxSteps": (1, _MAX_PLAN_STEPS),
        "maxSources": (1, 100),
        # 0 disables the total wall-clock deadline; per-output stall deadlines still apply.
        "modelTimeoutSeconds": (
            _MIN_FINITE_MODEL_TIMEOUT_SECONDS,
            _MAX_FINITE_MODEL_TIMEOUT_SECONDS,
        ),
        "toolTimeoutSeconds": (5, 600),
        # Same range as its parent: slow CPU and offloaded models need minutes to first token.
        "firstOutputTimeoutSeconds": (10, 3600),
    }
    for key, (minimum, maximum) in limits.items():
        # The sentinel is not a short timeout, so it skips the floor rather than lowering it.
        if key == "modelTimeoutSeconds" and budgets[key] == 0:
            continue
        if not minimum <= budgets[key] <= maximum:
            allowed = f"between {minimum} and {maximum}"
            if key == "modelTimeoutSeconds":
                allowed = f"0 (unlimited) or {allowed}"
            raise HTTPException(status_code = 400, detail = f"{key} must be {allowed}")
    # server-only UNSLOTH_RESEARCH_AUTO_SCRAPE=1 adds maxAutoScrape; defaults match legacy.
    from core.research_runs import _auto_scrape_default

    _auto_scrape = _auto_scrape_default()
    if _auto_scrape > 0:
        budgets["maxAutoScrape"] = _auto_scrape
    try:
        website_policy = normalize_website_policy(payload.websitePolicy)
    except ValueError as exc:
        raise HTTPException(status_code = 400, detail = str(exc)) from exc
    return {
        "model": model,
        "inferenceRequest": request,
        "ragScope": rag_scope,
        **({"mcpSources": mcp_sources} if mcp_sources and get_tool_policy() is not False else {}),
        "budgets": budgets,
        "websitePolicy": website_policy,
        "instructions": (payload.instructions or "").strip(),
        # stamped once so a run spanning midnight or a settings change keeps its starting date.
        "currentDate": current_date_prompt_line(request = http_request),
        "question": (payload.question or "").strip(),
        **({"stopWhenUnattended": True} if payload.stopWhenUnattended else {}),
    }


@router.post("", status_code = 202)
def create_research_run(
    payload: CreateResearchRun,
    request: Request,
    current_subject: str = Depends(get_current_subject),
):
    _require_tools_enabled()
    thread = get_chat_thread(payload.threadId)
    if thread is None:
        raise HTTPException(status_code = 404, detail = "Thread not found")
    user_message = get_chat_message(payload.threadId, payload.userMessageId)
    if user_message is None or user_message.get("role") != "user":
        raise HTTPException(
            status_code = 400, detail = "userMessageId must identify a user message in the thread"
        )
    # A handed-off question counts as the text (multimodal turns may have empty text).
    if not message_text_with_pastes(user_message).strip() and not (payload.question or "").strip():
        raise HTTPException(
            status_code = 400,
            detail = "Deep research requires a user message with non-empty text",
        )
    config = _sanitize_config(payload, thread, request)
    try:
        if db.has_thread_claim(payload.threadId):
            # A stopped run is re-pointed at this question instead of refusing every later message in the chat.
            run = db.rebind_cancelled(
                recovered_generation_id = payload.recoveredGenerationId,
                thread_id = payload.threadId,
                user_message_id = payload.userMessageId,
                assistant_message_id = payload.assistantMessageId,
                config = config,
            )
            if run is None:
                raise HTTPException(
                    status_code = 409,
                    detail = "This thread already has a Deep Research run",
                )
        else:
            run = db.create_run(
                recovered_generation_id = payload.recoveredGenerationId,
                run_id = uuid.uuid4().hex,
                owner_subject = current_subject,
                thread_id = payload.threadId,
                user_message_id = payload.userMessageId,
                assistant_message_id = payload.assistantMessageId,
                config = config,
            )
    except db.ResearchConflictError as exc:
        raise HTTPException(status_code = 409, detail = str(exc)) from exc
    except sqlite3.IntegrityError as exc:
        # Thread may be deleted after the check, so the FK insert fails; report 404, not a server fault.
        raise HTTPException(status_code = 404, detail = "Thread not found") from exc
    if run is None:
        raise HTTPException(status_code = 404, detail = "Thread not found")
    supervisor = getattr(request.app.state, "research_supervisor", None)
    if supervisor is not None:
        supervisor.note_request_address(request)
        supervisor.wake()
    # A rebind reuses a stopped run's id, so this attempt replaces whatever watch that one left.
    _watch_if_unattended_stop(request.app, run, replace = True)
    return run


@router.get("/active")
def active_research_runs(
    thread_id: str = Query(alias = "threadId"), current_subject: str = Depends(get_current_subject)
):
    return {
        "runs": db.list_active(thread_id),
        "hasRun": db.research_spent(thread_id),
    }


@router.get("/{run_id}")
def get_research_run(run_id: str, current_subject: str = Depends(get_current_subject)):
    return _require_run(run_id)


@router.put("/{run_id}/plan")
def update_research_plan(
    run_id: str,
    payload: UpdatePlan,
    current_subject: str = Depends(get_current_subject),
):
    _require_run(run_id)
    try:
        db.set_plan(run_id, payload.plan.model_dump(), payload.expectedRevision)
    except (db.ResearchConflictError, KeyError) as exc:
        raise HTTPException(status_code = 409, detail = str(exc)) from exc
    run = _require_run(run_id)
    _sync_assistant(run)
    return run


@router.post("/{run_id}/approve")
def approve_research_plan(
    run_id: str,
    payload: ApprovePlan,
    request: Request,
    current_subject: str = Depends(get_current_subject),
):
    _require_tools_enabled()
    run = _require_run(run_id)
    _refuse_claude_agent_via_api_key(request, _run_provider_type(run))
    _refuse_run_tools_only_on_peer(run)
    try:
        db.approve(run_id, payload.planRevision, payload.planHash)
    except (db.ResearchConflictError, KeyError) as exc:
        raise HTTPException(status_code = 409, detail = str(exc)) from exc
    supervisor = getattr(request.app.state, "research_supervisor", None)
    if supervisor is not None:
        supervisor.note_request_address(request)
        supervisor.wake()
    run = _require_run(run_id)
    _sync_assistant(run)
    return run


def cancel_bound_research(request: Request, generation: dict) -> None:
    for run in db.list_active(generation["threadId"]):
        if (
            run["assistantMessageId"] != generation["assistantMessageId"]
            or run["userMessageId"] != generation["userMessageId"]
        ):
            continue
        # A rebind reuses the run ID. Never stop its next attempt.
        try:
            status = db.request_cancel(
                run["id"], expected_attempt = run["retryCount"], original_attempt_only = True
            )
        except KeyError:
            return
        if status is None:
            return
        supervisor = getattr(request.app.state, "research_supervisor", None)
        if supervisor is not None and status == "cancelling":
            supervisor.cancel(run["id"])
        current = db.get_run(run["id"])
        if current is not None:
            _sync_assistant(current)


@router.post("/{run_id}/cancel")
def cancel_research_run(
    run_id: str,
    request: Request,
    current_subject: str = Depends(get_current_subject),
    expected_attempt: int | None = None,
    original_attempt_only: bool = False,
):
    _require_run(run_id)
    status = db.request_cancel(
        run_id, expected_attempt = expected_attempt, original_attempt_only = original_attempt_only
    )
    if status is None:
        raise HTTPException(status_code = 409, detail = "Research attempt changed")
    supervisor = getattr(request.app.state, "research_supervisor", None)
    if supervisor is not None and status == "cancelling":
        supervisor.cancel(run_id)
    run = _require_run(run_id)
    _sync_assistant(run)
    return run


@router.post("/{run_id}/retry")
def retry_research_run(
    run_id: str,
    request: Request,
    current_subject: str = Depends(get_current_subject),
    payload: RetryResearchRun | None = None,
):
    _require_tools_enabled()
    run = _require_run(run_id)
    _refuse_claude_agent_via_api_key(request, _run_provider_type(run))
    model_timeout = None
    website_policy = None
    inference_request = None
    if payload is not None:
        if payload.budgets and "modelTimeoutSeconds" in payload.budgets:
            model_timeout = int(payload.budgets["modelTimeoutSeconds"])
            if model_timeout != 0 and not (
                _MIN_FINITE_MODEL_TIMEOUT_SECONDS
                <= model_timeout
                <= _MAX_FINITE_MODEL_TIMEOUT_SECONDS
            ):
                raise HTTPException(
                    status_code = 400,
                    detail = "modelTimeoutSeconds must be 0 (unlimited) or between "
                    f"{_MIN_FINITE_MODEL_TIMEOUT_SECONDS} and {_MAX_FINITE_MODEL_TIMEOUT_SECONDS}",
                )
        if payload.websitePolicy is not None:
            try:
                website_policy = normalize_website_policy(payload.websitePolicy)
            except ValueError as exc:
                raise HTTPException(status_code = 400, detail = str(exc)) from exc
        if payload.inferenceRequest is not None:
            inference_request = _sanitize_inference_request(
                payload.inferenceRequest, get_chat_thread(run["threadId"]) or {}, request
            )
    if inference_request is None:
        _refuse_run_tools_only_on_peer(run)
    try:
        db.retry(
            run_id,
            model_timeout_seconds = model_timeout,
            website_policy = website_policy,
            inference_request = inference_request,
        )
    except (db.ResearchConflictError, KeyError) as exc:
        raise HTTPException(status_code = 409, detail = str(exc)) from exc
    supervisor = getattr(request.app.state, "research_supervisor", None)
    if supervisor is not None:
        supervisor.note_request_address(request)
        supervisor.wake()
    run = _require_run(run_id)
    _sync_assistant(run)
    # A new attempt under the same id, with a grace of its own.
    _watch_if_unattended_stop(request.app, run, replace = True)
    return run


# POST too: proxies that stream /v1/chat/completions still buffer a streamed GET until it closes.
@router.post("/{run_id}/events")
# Separate registration, out of the schema: one api_route would give both verbs one operationId.
@router.get("/{run_id}/events", include_in_schema = False)
async def research_events(
    run_id: str,
    request: Request,
    after: int | None = Query(None, ge = 0),
    last_event_id: str | None = Header(None, alias = "Last-Event-ID"),
    current_subject: str = Depends(get_current_subject),
):
    opening = _require_run(run_id)
    header_after = int(last_event_id) if last_event_id and last_event_id.isdigit() else 0
    cursor = max(after or 0, header_after)
    # Re-armed by its follower too: idempotent, and a watch can only have been lost with the process.
    if (opening.get("config") or {}).get("stopWhenUnattended"):
        _watch_if_unattended_stop(request.app, opening)
    # One token per stream, so a closing tab clears only its own stamp (state/run_subscribers.py).
    attendance_id = _attendance_id(run_id)
    follower = run_subscribers.new_follower_token()
    follower_account = current_account_id() or ""

    async def stream():
        nonlocal cursor
        loop = asyncio.get_running_loop()
        while True:
            # What state/unattended_runs.py reads to tell a watched run from one whose tab is gone.
            run_subscribers.mark_subscriber_seen(attendance_id, follower, follower_account)
            # off the default executor: parked followers there starved the run's own db writes.
            events = await loop.run_in_executor(
                _EVENT_WAIT_EXECUTOR,
                run_as,
                current_account(),
                db.wait_for_events,
                run_id,
                cursor,
                15,
            )
            # Not the wait executor: a short read must not queue behind parked waits.
            snapshot = await asyncio.to_thread(db.get_run, run_id)
            if snapshot is None:
                return
            # Once per batch: a reader keeps the last run it got, and a replay sent the same one, all sources
            # and steps included, with every event.
            run_sent = False
            for event in events:
                cursor = int(event["seq"])
                event_data = dict(event["data"])
                event_data["createdAt"] = event["createdAt"]
                if event["type"] not in _DELTA_ONLY_EVENTS and (
                    not run_sent or event["type"] in _TERMINAL_EVENTS
                ):
                    event_data["run"] = snapshot
                    run_sent = True
                data = json.dumps(event_data, separators = (",", ":"), ensure_ascii = False)
                yield f"id: {cursor}\nevent: {event['type']}\ndata: {data}\n\n"
            if snapshot["status"] in db.TERMINAL_STATUSES and cursor >= int(
                snapshot["lastEventSeq"]
            ):
                return
            if await request.is_disconnected():
                return
            if not events:
                yield ": keep-alive\n\n"

    async def stream_while_attended():
        try:
            async for frame in stream():
                yield frame
        finally:
            run_subscribers.subscriber_departed(attendance_id, follower, follower_account)

    return StreamingResponse(
        stream_while_attended(),
        media_type = "text/event-stream",
        headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
