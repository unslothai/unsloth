# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
from types import SimpleNamespace

import pytest

from core.inference import task_list, tools
from routes import inference


@pytest.mark.parametrize(
    "enabled, ui_events, tools_on, offered",
    [
        (["update_todos"], True, True, True),
        (["python"], True, True, False),
        (None, True, True, False),
        (["update_todos"], False, True, False),
        (["update_todos"], True, False, False),
    ],
)
def test_the_checklist_is_offered_only_to_a_chat_tab_that_names_it(
    monkeypatch, enabled, ui_events, tools_on, offered
):
    monkeypatch.setattr(inference, "_thread_has_conversation_archive", lambda _tid: False)
    monkeypatch.setattr(inference, "_enabled_agent_skills", lambda: [])
    payload = SimpleNamespace(
        enabled_tools = enabled, rag_scope = None, thread_id = None, bypass_permissions = False
    )
    selected = asyncio.run(
        inference._select_request_tools(
            payload, tools_on = tools_on, mcp_allowed = False, ui_events = ui_events
        )
    )
    assert ("update_todos" in [tool["function"]["name"] for tool in selected]) is offered


def test_it_runs_without_asking_and_malformed_lists_are_errors_the_model_can_fix():
    assert tools.never_needs_approval("update_todos")
    todo = lambda status, step = "Fit": {"step": step, "status": status}
    for todos in (
        None,
        [],
        [todo("pending", " ")],
        [todo("doing")],
        [todo("in_progress")] * 2,
        [todo("pending")] * (task_list.MAX_ITEMS + 1),
    ):
        assert task_list.execute({"todos": todos}).startswith("Error:"), todos
