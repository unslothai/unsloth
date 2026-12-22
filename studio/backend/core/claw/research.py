# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Deep Research started by the claw: a normal Studio research chat whose report comes back to the owner (core.claw.watch delivers it)."""

from __future__ import annotations

import threading
import uuid
from typing import TYPE_CHECKING, Any, Optional

from core.claw import store

if TYPE_CHECKING:
    from core.claw.service import ClawService

RUNS_KEY = "research_runs"
MAX_RUNS = 3
QUESTION_CHARS = 2000
TITLE_CHARS = 80
STARTED = (
    "Deep Research has started on that question. It takes several minutes or more, and the report "
    "is sent to the owner on its own when it is ready. Tell the owner so in one sentence. Do not "
    "research it yourself."
)
_lock = threading.Lock()


def waiting() -> list[dict]:
    return store.get_state(RUNS_KEY, [])


def forget(run_id: str) -> None:
    with _lock:
        store.set_state(RUNS_KEY, [run for run in waiting() if run["id"] != run_id])


def _inference(model: Optional[str], loaded: Optional[str]) -> Optional[dict[str, Any]]:
    from routes.inference import _connection_model_ref
    from storage import providers_db

    connection = _connection_model_ref(model) if model else None
    if connection is None:
        return {"model": model or loaded} if model or loaded else None
    provider_id, external = connection
    provider = providers_db.get_provider(provider_id) or {}
    return {
        "model": model,
        "providerId": provider_id,
        "providerType": provider.get("provider_type"),
        "externalModel": external,
    }


def start(claw: "ClawService", question: str, loaded: Optional[str]) -> str:
    """Open a research chat on `question` and queue its run; runs in a tool thread."""
    from fastapi import HTTPException

    from core.claw.conversation import save_message
    from routes.research_runs import CreateResearchRun, create_research_run
    from storage import studio_db

    question = " ".join(question.split())[:QUESTION_CHARS]
    if not question:
        return "Error: question is required."
    if len(waiting()) >= MAX_RUNS:
        return f"Error: {MAX_RUNS} research runs are already going. Wait for one to finish."
    inference = _inference(claw.models.turn_model(), loaded)
    if inference is None:
        return "Error: no model is loaded, so research cannot start."
    now = store.now_ms()
    thread_id, message_id = str(uuid.uuid4()), str(uuid.uuid4())
    studio_db.upsert_chat_thread(
        {
            "id": thread_id,
            "title": question[:TITLE_CHARS],
            "modelType": "base",
            "modelId": inference["model"],
            "createdAt": now,
            "updatedAt": now,
            "archived": False,
        }
    )
    save_message(thread_id, message_id, None, "user", question, {"research": True}, now)
    knowledge = (claw.config.get("knowledge") or {}).get("base")
    try:
        run = create_research_run(
            CreateResearchRun(
                threadId = thread_id,
                userMessageId = message_id,
                question = question,
                inferenceRequest = inference,
                ragScope = {"kb_id": knowledge} if knowledge else None,
            ),
            claw.models.internal_request("/api/research/runs"),
            claw.owner_subject,
        )
    except HTTPException as exc:
        studio_db.delete_chat_threads([thread_id])
        return f"Error: research could not start: {exc.detail}"
    with _lock:
        store.set_state(
            RUNS_KEY, [*waiting(), {"id": run["id"], "question": question, "threadId": thread_id}]
        )
    return STARTED


def approve(claw: "ClawService", run: dict) -> None:
    """Accept the plan as drafted: nobody is at the research chat to edit it."""
    from routes.research_runs import ApprovePlan, approve_research_plan
    approve_research_plan(
        run["id"],
        ApprovePlan(planRevision = run["planRevision"], planHash = run["planHash"]),
        claw.models.internal_request(f"/api/research/runs/{run['id']}/approve"),
        claw.owner_subject,
    )
