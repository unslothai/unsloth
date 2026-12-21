# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import types

from core.inference import task_list
from core.inference import tools as tools_mod


def _selected(
    enabled,
    ui_events = True,
    tools_on = True,
):
    import routes.inference as routes_mod

    payload = types.SimpleNamespace(
        enabled_tools = enabled, rag_scope = None, thread_id = None, bypass_permissions = False
    )
    tools = asyncio.run(
        routes_mod._select_request_tools(
            payload, tools_on = tools_on, mcp_allowed = False, ui_events = ui_events
        )
    )
    return {tool["function"]["name"] for tool in tools}


def test_the_checklist_is_offered_only_to_a_chat_tab_that_names_it(monkeypatch):
    import routes.inference as routes_mod

    monkeypatch.setattr(routes_mod, "_thread_has_conversation_archive", lambda _tid: False)
    monkeypatch.setattr(routes_mod, "_enabled_agent_skills", lambda: [])
    assert {"python", "update_todos"} <= _selected(["python", "update_todos"])
    # Without UI frames nothing draws the list.
    for enabled, kwargs in (
        (None, {}),
        (["python"], {}),
        (["update_todos"], {"ui_events": False}),
        (["update_todos"], {"tools_on": False}),
    ):
        assert "update_todos" not in _selected(enabled, **kwargs), (enabled, kwargs)


def test_updating_the_checklist_runs_without_asking():
    assert tools_mod.never_needs_approval("update_todos")
    assert not tools_mod.is_potentially_unsafe_tool_call("update_todos", {"todos": []})


def test_the_result_summarises_progress_for_the_model():
    todos = [
        {"step": "Read the data", "status": "completed"},
        {"step": "Fit the model", "status": "in_progress"},
        {"step": "Plot results", "status": "pending"},
    ]
    assert (
        tools_mod.execute_tool("update_todos", {"todos": todos})
        == "Task list updated: 1 of 3 done. Working on: Fit the model."
    )
    done = [{**todo, "status": "completed"} for todo in todos]
    assert task_list.execute({"todos": done}).endswith("All steps are done.")


def test_malformed_lists_come_back_as_errors_the_model_can_fix():
    two_active = [{"step": "a", "status": "in_progress"}, {"step": "b", "status": "in_progress"}]
    for arguments in (
        {},
        {"todos": []},
        {"todos": "a, b"},
        {"todos": [{"step": " ", "status": "pending"}]},
        {"todos": [{"step": "a", "status": "doing"}]},
        {"todos": two_active},
        {"todos": [{"step": str(n), "status": "pending"} for n in range(task_list.MAX_ITEMS + 1)]},
    ):
        assert task_list.execute(arguments).startswith("Error:"), arguments
