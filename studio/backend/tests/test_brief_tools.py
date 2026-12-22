# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Tool descriptions for a small window."""

import asyncio
import copy
import json
from types import SimpleNamespace

import pytest

from core.chat_memory import TOOL as MEMORY_TOOL
from core.inference import tools as studio_tools
from core.inference.brief_tools import (
    SHORT,
    TOOLS_SHARE,
    brief_tools as brief,
    fit_tool_descriptions,
)
from core.inference.task_list import TOOL as TASK_LIST
from core.inference.tool_tasks import with_background_tools

EVERY_TOOL = with_background_tools(
    [tool for tool in studio_tools.ALL_TOOLS if tool["function"]["name"] != "view_image"]
    + [TASK_LIST, studio_tools.READ_SKILL_TOOL, MEMORY_TOOL, studio_tools.ASK_USER_TOOL]
)


def _tokens(tools):
    return len(json.dumps(tools, ensure_ascii = False)) / 4


def _bare(value):
    """The schema without its descriptions."""
    if isinstance(value, dict):
        return {
            key: _bare(item)
            for key, item in value.items()
            if not (key == "description" and isinstance(item, str))
        }
    return [_bare(item) for item in value] if isinstance(value, list) else value


def _descriptions(value):
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "description" and isinstance(item, str):
                yield item
            else:
                yield from _descriptions(item)
    elif isinstance(value, list):
        for item in value:
            yield from _descriptions(item)


def test_tools_that_fit_are_not_touched():
    assert fit_tool_descriptions(EVERY_TOOL, 32_768) is EVERY_TOOL
    one = [studio_tools.WEB_SEARCH_TOOL]
    assert fit_tool_descriptions(one, 4096) == one


@pytest.mark.parametrize("window", [2048, 4096, 8192])
def test_a_small_window_keeps_every_tool_parameter_and_type(window):
    before = copy.deepcopy(EVERY_TOOL)
    fitted = fit_tool_descriptions(EVERY_TOOL, window)
    assert _tokens(fitted) < _tokens(EVERY_TOOL)
    assert _bare(fitted) == _bare(EVERY_TOOL)
    assert EVERY_TOOL == before
    # Each tool in full, in its short text, or in first sentences when it has none.
    full = list(_descriptions(EVERY_TOOL))
    for tool, whole in zip(fitted, EVERY_TOOL):
        text = tool["function"]["description"]
        assert (
            tool == whole
            or text == SHORT.get(tool["function"]["name"])
            or whole["function"]["description"].startswith(text)
        )
    assert all(
        any(text.startswith(part) for text in full)
        for part in _descriptions(fitted)
        if part not in SHORT.values()
    )


def test_every_short_text_belongs_to_a_tool_and_is_shorter():
    tools = {tool["function"]["name"]: tool for tool in EVERY_TOOL}
    assert set(SHORT) <= set(tools)
    for name, text in SHORT.items():
        assert len(text) < len(" ".join(_descriptions(tools[name])))


def test_more_room_says_more():
    sizes = [_tokens(fit_tool_descriptions(EVERY_TOOL, window)) for window in (4096, 8192, 16_384)]
    assert sizes == sorted(sizes) and sizes[0] < sizes[1] < sizes[2]
    assert sizes[1] <= 8192 * TOOLS_SHARE * 1.05


def test_the_same_window_always_gets_the_same_words():
    assert fit_tool_descriptions(EVERY_TOOL, 4096) == fit_tool_descriptions(EVERY_TOOL, 4096)


def test_an_abbreviation_does_not_end_a_sentence():
    tool = {
        "type": "function",
        "function": {
            "name": "save",
            "description": "Save a fact, e.g. You prefer tea. Then stop.",
            "parameters": {"type": "object", "properties": {}},
        },
    }
    assert (
        brief([tool], 1, 100)[0]["function"]["description"] == "Save a fact, e.g. You prefer tea."
    )


def test_mcp_tools_stay_as_they_are_and_in_place():
    listing = {
        "type": "function",
        "function": {
            "name": "mcp_tool_search",
            "description": "Find a tool. Available: mail, calendar. " * 40,
            "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
        },
    }
    server = copy.deepcopy(listing)
    server["function"]["name"] = "mcp__mail__send"
    fitted = fit_tool_descriptions([*EVERY_TOOL, listing, server, EVERY_TOOL[0]], 4096)
    assert fitted[-3:-1] == [listing, server]
    assert [tool["function"]["name"] for tool in fitted[: len(EVERY_TOOL)]] == [
        tool["function"]["name"] for tool in EVERY_TOOL
    ]


def _selected(monkeypatch, loaded, **kwargs):
    from routes import inference

    monkeypatch.setattr(inference, "_monitor_context_length", lambda: loaded)
    monkeypatch.setattr(inference, "_enabled_agent_skills", lambda: [])
    payload = inference.ChatCompletionRequest(
        model = "local",
        messages = [{"role": "user", "content": "hi"}],
        enabled_tools = ["web_search", "python", "terminal", "edit_file", "render_html"],
    )
    return asyncio.run(
        inference._select_request_tools(payload, tools_on = True, mcp_allowed = False, **kwargs)
    )


def test_a_local_model_gets_tools_sized_for_its_window(monkeypatch):
    engine = SimpleNamespace()
    small = _selected(monkeypatch, 2048, engine = engine)
    large = _selected(monkeypatch, 131_072, engine = engine)
    assert _tokens(small) < _tokens(large)
    assert _bare(small) == _bare(large)
    # A connected provider is not described by the model that happens to be loaded here.
    assert _selected(monkeypatch, 2048) == large
    assert _selected(monkeypatch, None, window = 2048) == small


def test_the_general_tips_go_where_the_descriptions_are_short():
    from routes import inference

    def tips(window):
        return inference._build_tool_action_nudge(
            tools = fit_tool_descriptions(EVERY_TOOL, window),
            model_name = "qwen3.5-4b",
            full_access = True,
        )

    small, large = tips(2048), tips(131_072)
    environment = inference._full_access_tip(["python", "terminal", "edit_file"])
    assert environment in small and environment in large
    for general in (
        inference._TOOL_BASE_NUDGE,
        inference._TOOL_CODE_TIP,
        inference._TOOL_ARTIFACT_TIP,
        inference._TOOL_MEMORY_TIP,
    ):
        assert general in large and general not in small
