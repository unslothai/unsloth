# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


from __future__ import annotations

import json
import os
from typing import Any, Optional

from loggers import get_logger

from core.claw.prompt import SKILL_CARD

logger = get_logger(__name__)

UNFINISHED = "unfinished"
# What send_file had queued for the reply: the steps say so, and a later attempt does not send it again.
QUEUED = "queuedFiles"
CUT_RESULT = (
    "(No result: this was cut off. It may not have run, or may have run partly or fully. Check what "
    "it did before you run it again.)"
)


def is_call(part: Any) -> bool:
    return (
        isinstance(part, dict)
        and part.get("type") == "tool-call"
        and part.get("toolName") != SKILL_CARD
    )


def finished(parts: list[dict]) -> list[dict]:
    last = max((index for index, part in enumerate(parts) if is_call(part)), default = -1)
    return [
        {**part, "result": CUT_RESULT} if is_call(part) and part.get("result") is None else part
        for part in parts[: last + 1]
    ]


def live_parts(steps: Any) -> list[dict]:
    from core.claw.engine import partial_parts
    return finished(partial_parts(steps)) if steps is not None else []


def recover(run_id: str) -> list[dict]:
    from core.scheduled_tasks.scheduler import _ToolSteps
    from storage import chat_generation_runs_db as runs_db

    steps, after = _ToolSteps(), 0
    while events := runs_db.list_events(run_id, after):
        for event in events:
            after = event["seq"]
            payload = event["payload"]
            if event["type"] != "chunk" or not isinstance(payload, dict):
                continue
            nested = payload.get("_toolEvent")
            if isinstance(payload.get("type"), str):
                steps._tool_event(payload)
            elif isinstance(nested, dict):
                steps._tool_event(nested)
            for choice in payload.get("choices") or []:
                steps._delta(choice.get("delta") or {})
    return live_parts(steps)


def unfinished(thread_id: Optional[str], asked: list[str]) -> tuple[list[dict], list[str]]:
    from storage import studio_db

    parts: list[dict] = []
    ids: list[str] = []
    for message in studio_db.list_chat_messages(thread_id) if thread_id else []:
        claw = (message.get("metadata") or {}).get("claw") or {}
        if (
            message.get("role") == "assistant"
            and claw.get(UNFINISHED)
            and message.get("parentId") in asked
        ):
            parts += finished(message.get("content") or [])
            ids.append(message["id"])
    return parts, ids


def queued(thread_id: Optional[str], ids: list[str]) -> list[dict]:
    """The files that the unfinished replies had queued and that are still there."""
    from storage import studio_db

    files: dict[str, dict] = {}
    for message_id in ids:
        message = studio_db.get_chat_message(thread_id, message_id) or {}
        for file in ((message.get("metadata") or {}).get("claw") or {}).get(QUEUED) or []:
            if os.path.isfile(file.get("path") or ""):
                files[file["path"]] = file
    return list(files.values())


def job_done(parts: list[dict]) -> Optional[dict]:
    """What the run has reported already: the model sees its call and does not make it again."""
    from core.claw.prompt import _call_arguments
    from core.claw.tools import job_report

    for part in parts:
        if is_call(part) and part.get("toolName") == "job_done":
            if str(part.get("result") or "").startswith("Recorded"):
                args = json.loads(_call_arguments(part))
                return job_report(args) if isinstance(args, dict) else None
    return None


def of_run(thread_id: Optional[str]) -> tuple[Optional[dict], list[dict], list[str]]:
    from storage import studio_db

    messages = studio_db.list_chat_messages(thread_id) if thread_id else []
    question = next((message for message in messages if message.get("role") == "user"), None)
    if question is None:
        return None, [], []
    parts, ids = unfinished(thread_id, [question["id"]])
    return (question, parts, ids) if parts else (None, [], [])


def forget(thread_id: str, ids: list[str]) -> None:
    from storage import studio_db
    if ids:
        studio_db.sync_chat_messages(
            thread_id, [], prune_missing = True, deleted_message_ids = ids, return_rows = False
        )


def as_messages(parts: list[dict]) -> list[dict]:
    from core.claw import prompt
    return prompt._assistant_messages(parts, [0]) if parts else []
