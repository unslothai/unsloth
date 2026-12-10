# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Scheduled tasks: a prompt that runs on a schedule and posts the answer to a new chat."""

from __future__ import annotations

import uuid
from typing import Annotated, Literal, Optional, Union

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from pydantic import AfterValidator, BaseModel, ConfigDict, Field

from auth import policy
from auth.authentication import authenticated_via_api_key, get_current_subject
from core.scheduled_tasks.schedule import InvalidSchedule, Schedule, next_run_after, parse_schedule
from storage import scheduled_tasks_db as db

router = APIRouter()

_NOT_FOUND = "Scheduled task not found"


def _not_blank(value: str) -> str:
    value = value.strip()
    if not value:
        raise ValueError("must not be blank")
    return value


def _unique(values: list) -> list:
    if len(set(values)) != len(values):
        raise ValueError("must not repeat")
    return values


Title = Annotated[str, Field(max_length = 120), AfterValidator(_not_blank)]
Prompt = Annotated[str, Field(max_length = 20_000), AfterValidator(_not_blank)]
TimeZoneName = Annotated[str, Field(max_length = 64)]
# Which finished runs get a toast and system notification; every run's chat still shows unread in Recents.
Notify = Literal["all", "failures", "none"]
TaskModel = Annotated[str, Field(max_length = 512), AfterValidator(_not_blank)]
# lowest/highest are relative and resolved per run (local levels are known only once loaded); null = model default.
ReasoningEffort = Literal[
    "off", "lowest", "highest", "minimal", "low", "medium", "high", "xhigh", "max"
]
ProjectId = Annotated[str, Field(max_length = 128), AfterValidator(_not_blank)]
McpServerId = Annotated[str, Field(max_length = 128), AfterValidator(_not_blank)]
McpServerIds = Annotated[list[McpServerId], Field(max_length = 64)]
ThreadId = Annotated[str, Field(max_length = 128), AfterValidator(_not_blank)]
# Chat's tools: web search, the Code group (Python, Terminal, file edits) and computer use.
Tool = Literal["web_search", "code", "computer"]
Tools = Annotated[list[Tool], Field(max_length = 3), AfterValidator(_unique)]


# Chat's skill name rule (SKILL_NAME_PATTERN in skills-api.ts).
def _no_double_hyphen(value: str) -> str:
    if "--" in value:
        raise ValueError("skill names have no double hyphen")
    return value


SkillName = Annotated[
    str,
    Field(pattern = r"^[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?$"),
    AfterValidator(_no_double_hyphen),
]
# At least one: an empty list would offer read_skill with nothing it may read.
SkillNames = Annotated[list[SkillName], Field(min_length = 1, max_length = 64), AfterValidator(_unique)]
# "*" is every enabled skill (chat's default), a list only those, null skills off.
Skills = Optional[Union[Literal["*"], SkillNames]]
Access = Literal["sandboxed", "full"]
SandboxLevel = Literal["high", "low"]
MaxToolCalls = Annotated[int, Field(ge = 1, le = 200)]
MaxRunMinutes = Annotated[int, Field(ge = 1, le = 360)]
# Fields an update may set back to null, unlike the rest, where null means unchanged.
_CLEARABLE = ("model", "reasoningEffort", "projectId", "threadId", "skills")


class ScheduledTaskCreate(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    title: Title
    prompt: Prompt
    schedule: Schedule
    timezone: TimeZoneName
    enabled: bool = True
    notify: Notify = "all"
    named: bool = True
    model: Optional[TaskModel] = None
    reasoningEffort: Optional[ReasoningEffort] = None
    allowModelLoad: bool = False
    archiveSuccessful: bool = False
    projectId: Optional[ProjectId] = None
    tools: Tools = Field(default_factory = list)
    skills: Skills = None
    access: Access = "sandboxed"
    sandboxLevel: SandboxLevel = "high"
    maxToolCalls: MaxToolCalls = 50
    maxRunMinutes: MaxRunMinutes = 30
    mcpServerIds: McpServerIds = Field(default_factory = list)
    threadId: Optional[ThreadId] = None


class ScheduledTaskUpdate(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    title: Optional[Title] = None
    prompt: Optional[Prompt] = None
    schedule: Optional[Schedule] = None
    timezone: Optional[TimeZoneName] = None
    enabled: Optional[bool] = None
    notify: Optional[Notify] = None
    named: Optional[bool] = None
    model: Optional[TaskModel] = None
    reasoningEffort: Optional[ReasoningEffort] = None
    allowModelLoad: Optional[bool] = None
    archiveSuccessful: Optional[bool] = None
    projectId: Optional[ProjectId] = None
    tools: Optional[Tools] = None
    skills: Skills = None
    access: Optional[Access] = None
    sandboxLevel: Optional[SandboxLevel] = None
    maxToolCalls: Optional[MaxToolCalls] = None
    maxRunMinutes: Optional[MaxRunMinutes] = None
    mcpServerIds: Optional[McpServerIds] = None
    threadId: Optional[ThreadId] = None


class RunNowRequest(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    loadModel: bool = False


class ScheduledTaskRun(BaseModel):
    id: str
    taskId: str
    source: Literal["schedule", "manual"]
    status: Literal["queued", "running", "succeeded", "failed"]
    scheduledFor: Optional[int] = None
    createdAt: int
    startedAt: Optional[int] = None
    finishedAt: Optional[int] = None
    threadId: Optional[str] = None
    model: Optional[str] = None
    # no_model, model_not_loaded, model_load_failed, connection_unavailable, timeout, cancelled,
    # interrupted, time_limit, tools_disabled, computer_busy, computer_off, computer_no_idle_time,
    # computer_unavailable or empty.
    errorCode: Optional[str] = None
    error: Optional[str] = None


class FinishedScheduledTaskRun(ScheduledTaskRun):
    taskTitle: str
    taskNotify: Notify
    taskModel: Optional[str] = None


class ScheduledTask(BaseModel):
    id: str
    title: str
    prompt: str
    schedule: Schedule
    timezone: str
    enabled: bool
    notify: Notify
    named: bool
    model: Optional[str] = None
    reasoningEffort: Optional[ReasoningEffort] = None
    allowModelLoad: bool = False
    archiveSuccessful: bool = False
    projectId: Optional[str] = None
    tools: list[Tool] = Field(default_factory = list)
    # Not the request rule: a row the rule has since tightened must still list.
    skills: Optional[Union[Literal["*"], list[str]]] = None
    access: Access = "sandboxed"
    sandboxLevel: SandboxLevel = "high"
    maxToolCalls: int = 50
    maxRunMinutes: int = 30
    mcpServerIds: McpServerIds = Field(default_factory = list)
    threadId: Optional[str] = None
    status: Literal["active", "paused", "completed"]
    nextRunAt: Optional[int] = None
    createdAt: int
    updatedAt: int
    lastRun: Optional[ScheduledTaskRun] = None


class ScheduledTaskList(BaseModel):
    tasks: list[ScheduledTask]
    # Server clock (nextRunAt and run times use it); clients time refreshes from it.
    now: int
    # Why this caller can't schedule computer use, or None when they can.
    computerUseUnavailable: Optional[str] = None
    # off, no_idle_time (worded by the UI) or other (shown with computerUseUnavailable's text).
    computerUseUnavailableCode: Optional[Literal["off", "no_idle_time", "other"]] = None


class ScheduledTaskActivity(BaseModel):
    now: int
    runs: list[FinishedScheduledTaskRun]
    more: bool = False
    activeRuns: int
    nextRunAt: Optional[int] = None


def _live_chats(tasks: list[dict]) -> set[str]:
    from storage import studio_db

    thread_ids = list({task["threadId"] for task in tasks if task.get("threadId")})
    if not thread_ids:
        return set()
    conn = studio_db.get_connection()
    try:
        rows = conn.execute(
            "SELECT id FROM chat_threads WHERE COALESCE(pair_id, '') = '' AND id IN "
            f"({', '.join('?' for _ in thread_ids)})",
            thread_ids,
        ).fetchall()
    finally:
        conn.close()
    return {row["id"] for row in rows}


def _response(task: dict, live_chats: Optional[set[str]] = None) -> dict:
    status = (
        "paused" if not task["enabled"] else "completed" if task["nextRunAt"] is None else "active"
    )
    if live_chats is None:
        live_chats = _live_chats([task])
    # Once its chat is deleted a task's runs open their own chats, as if it had none.
    thread_id = task.get("threadId") if task.get("threadId") in live_chats else None
    return {**task, "threadId": thread_id, "status": status}


def _existing_project(project_id: Optional[str]) -> Optional[str]:
    from storage import studio_db
    if project_id is not None and studio_db.get_chat_project(project_id) is None:
        raise HTTPException(status_code = 400, detail = "Project not found")
    return project_id


def _existing_chat(thread_id: Optional[str]) -> Optional[str]:
    from storage import studio_db

    if thread_id is None:
        return None
    thread = studio_db.get_chat_thread(thread_id)
    if thread is None or thread.get("pairId"):
        raise HTTPException(status_code = 400, detail = "Chat not found")
    return thread_id


def _next_run(task: dict, now: int) -> Optional[int]:
    try:
        # Creation, a timing change, or resume starts a fresh hourly interval from now.
        following = next_run_after(parse_schedule(task["schedule"]), task["timezone"], now)
    except InvalidSchedule as exc:
        raise HTTPException(status_code = 400, detail = str(exc)) from None
    if following is None and task["enabled"]:
        raise HTTPException(status_code = 400, detail = "Pick a time in the future.")
    return following if task["enabled"] else None


def _require_ui_session(via_api_key: bool) -> None:
    """Tasks run as the account and may load models or spend saved keys: signed-in users only, never API keys."""
    if via_api_key:
        raise HTTPException(
            status_code = 403,
            detail = "Scheduled tasks can only be changed from the Unsloth app, not with an API key.",
        )


def _check_tool_grants(stored: Optional[dict], changes: dict) -> None:
    """Full access and computer use are the installation owner's, and computer use needs Full access.

    Judged on the task as it will be after the change, so switching a computer task to sandboxed is refused too.
    """
    if changes.get("access") == "full" or "computer" in changes.get("tools", ()):
        if not policy.full_access_permitted() or policy.api_full_access_refused():
            raise HTTPException(
                status_code = 403,
                detail = "Only the installation owner can give a task Full access or computer use.",
            )
    task = {**(stored or {}), **changes}
    if "computer" in task["tools"] and task["access"] != "full":
        raise HTTPException(status_code = 422, detail = "Computer use needs Full access.")
    # Only when turning it on: a task that already has it can still be edited, or turned off.
    if "computer" in task["tools"] and "computer" not in (stored or {}).get("tools", ()):
        reason = _computer_unavailable()
        if reason:
            raise HTTPException(status_code = 422, detail = reason)


def _computer_unavailable() -> Optional[str]:
    """Why this caller's scheduled tasks can't use the computer, or None when they can."""
    from core.inference.computer_use import policy as computer_policy
    try:
        return computer_policy.scheduled_unavailable_reason()
    except Exception:  # noqa: BLE001 - an unreadable desktop reads as unavailable
        return computer_policy.NO_IDLE_TIME


def _wake_scheduler(request: Request) -> None:
    scheduler = getattr(request.app.state, "scheduled_task_scheduler", None)
    if scheduler is not None:
        scheduler.wake()


@router.get("", response_model = ScheduledTaskList)
def list_scheduled_tasks(current_subject: str = Depends(get_current_subject)):
    from core.inference.computer_use import policy as computer_policy

    tasks = db.list_tasks()
    live_chats = _live_chats(tasks)
    reason = _computer_unavailable()
    return {
        "tasks": [_response(task, live_chats) for task in tasks],
        "now": db.now_ms(),
        "computerUseUnavailable": reason,
        "computerUseUnavailableCode": computer_policy.scheduled_unavailable_code(reason),
    }


@router.post("", status_code = 201, response_model = ScheduledTask)
def create_scheduled_task(
    payload: ScheduledTaskCreate,
    request: Request,
    current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    _require_ui_session(via_api_key)
    now = db.now_ms()
    task = {
        "id": str(uuid.uuid4()),
        "ownerSubject": current_subject,
        "title": payload.title,
        "prompt": payload.prompt,
        "schedule": payload.schedule.model_dump(),
        "timezone": payload.timezone,
        "enabled": payload.enabled,
        "notify": payload.notify,
        "named": payload.named,
        "model": payload.model,
        "reasoningEffort": payload.reasoningEffort,
        "allowModelLoad": payload.allowModelLoad,
        "archiveSuccessful": payload.archiveSuccessful,
        "projectId": _existing_project(payload.projectId),
        "tools": payload.tools,
        "skills": payload.skills,
        "access": payload.access,
        "sandboxLevel": payload.sandboxLevel,
        "maxToolCalls": payload.maxToolCalls,
        "maxRunMinutes": payload.maxRunMinutes,
        "mcpServerIds": list(dict.fromkeys(payload.mcpServerIds)),
        "threadId": _existing_chat(payload.threadId),
        "createdAt": now,
        "updatedAt": now,
    }
    _check_tool_grants(None, task)
    task["nextRunAt"] = _next_run(task, now)
    try:
        created = db.create_task(task)
    except db.TaskLimitReached:
        raise HTTPException(
            status_code = 409,
            detail = f"You can have up to {db.MAX_TASKS} scheduled tasks. Delete one to add another.",
        ) from None
    _wake_scheduler(request)
    return _response(created)


# Declared ahead of /{task_id} so "runs" is never read as a task id.
@router.get("/runs", response_model = ScheduledTaskActivity)
def scheduled_task_activity(
    since: Optional[int] = Query(default = None, ge = 0, le = 2**63 - 1),
    current_subject: str = Depends(get_current_subject),
):
    """Runs finished since ``since`` (ms), for a client that notifies when results arrive."""
    return {"now": db.now_ms(), **db.activity(since)}


@router.get("/{task_id}", response_model = ScheduledTask)
def get_scheduled_task(task_id: str, current_subject: str = Depends(get_current_subject)):
    task = db.get_task(task_id)
    if task is None:
        raise HTTPException(status_code = 404, detail = _NOT_FOUND)
    return _response(task)


@router.patch("/{task_id}", response_model = ScheduledTask)
def update_scheduled_task(
    task_id: str,
    payload: ScheduledTaskUpdate,
    request: Request,
    current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    _require_ui_session(via_api_key)
    changes = payload.model_dump(exclude_unset = True, exclude_none = True)
    changes.update(
        {key: getattr(payload, key) for key in _CLEARABLE if key in payload.model_fields_set}
    )
    if "mcpServerIds" in changes:
        changes["mcpServerIds"] = list(dict.fromkeys(changes["mcpServerIds"]))
    if changes.get("projectId") is not None:
        _existing_project(changes["projectId"])
    if changes.get("threadId") is not None:
        _existing_chat(changes["threadId"])
    stored = db.get_task(task_id)
    if stored is None:
        raise HTTPException(status_code = 404, detail = _NOT_FOUND)
    _check_tool_grants(stored, changes)
    now = db.now_ms()
    # Only on schedule, time zone or enabled changes: a rename or resent value keeps an overdue run due.
    updated = db.update_task(task_id, changes, lambda task: _next_run(task, now))
    if updated is None:
        raise HTTPException(status_code = 404, detail = _NOT_FOUND)
    _wake_scheduler(request)
    return _response(updated)


@router.delete("/{task_id}", status_code = 204, response_class = Response)
def delete_scheduled_task(
    task_id: str,
    request: Request,
    current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    _require_ui_session(via_api_key)
    stored = db.get_task(task_id)
    if not db.delete_task(task_id):
        raise HTTPException(status_code = 404, detail = _NOT_FOUND)
    scheduler = getattr(request.app.state, "scheduled_task_scheduler", None)
    if scheduler is not None:
        scheduler.cancel_task_run(task_id)
    if stored is not None:
        # Its own folder, once its last run lets go. Also with a projectId: a deleted project leaves
        # the id behind and runs fall back to this folder. A project's folder is never touched.
        from core.scheduled_tasks.scheduler import remove_task_folder_when_idle
        remove_task_folder_when_idle(task_id)
    return Response(status_code = 204)


@router.post("/{task_id}/run", status_code = 202, response_model = ScheduledTaskRun)
def run_scheduled_task_now(
    task_id: str,
    request: Request,
    payload: Optional[RunNowRequest] = None,
    current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    """Queue a run outside the schedule; the next scheduled run is unaffected."""
    _require_ui_session(via_api_key)
    try:
        run = db.request_run(task_id, allow_model_load = payload is not None and payload.loadModel)
    except db.TaskRunActive:
        raise HTTPException(status_code = 409, detail = "This task is already running.") from None
    if run is None:
        raise HTTPException(status_code = 404, detail = _NOT_FOUND)
    _wake_scheduler(request)
    return run
