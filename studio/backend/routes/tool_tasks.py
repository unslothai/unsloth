# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Background python/terminal calls of a chat: list, read and stop, scoped to the signed-in account."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query

from auth.authentication import get_current_subject
from core.inference import tool_tasks
from core.inference.tool_loop_controller import redact_studio_credentials

router = APIRouter()


def _public(task: tool_tasks.ToolTask, lines: int) -> dict:
    data = task.public(lines)
    data["tail"] = redact_studio_credentials(data["tail"])
    data["command"] = redact_studio_credentials(data["command"])
    return data


@router.get("")
async def list_tool_tasks(
    thread_id: str = Query(..., min_length = 1, max_length = 128),
    lines: int = Query(0, ge = 0, le = 400),
    _subject: str = Depends(get_current_subject),
):
    return {"tasks": [_public(task, lines) for task in tool_tasks.thread_tasks(thread_id)]}


@router.get("/by-label")
async def get_tool_task_by_label(
    thread_id: str = Query(..., min_length = 1, max_length = 128),
    label: str = Query(..., min_length = 1, max_length = 32),
    lines: int = Query(40, ge = 0, le = 400),
    _subject: str = Depends(get_current_subject),
):
    task = tool_tasks.find_task(thread_id, label)
    if task is None:
        raise HTTPException(status_code = 404, detail = "No such background task")
    return _public(task, lines)


@router.get("/{task_id}")
async def get_tool_task(
    task_id: str,
    lines: int = Query(40, ge = 0, le = 400),
    _subject: str = Depends(get_current_subject),
):
    task = tool_tasks.get_task(task_id)
    if task is None:
        raise HTTPException(status_code = 404, detail = "No such background task")
    return _public(task, lines)


@router.post("/{task_id}/stop")
async def stop_tool_task(task_id: str, _subject: str = Depends(get_current_subject)):
    task = tool_tasks.get_task(task_id)
    if task is None:
        raise HTTPException(status_code = 404, detail = "No such background task")
    stopped = task.stop("user")
    return {"stopped": stopped, "task": _public(task, 0)}
