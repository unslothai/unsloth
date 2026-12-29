# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import copy
import json
from types import SimpleNamespace

import pytest

from core.chat_memory import TOOL as MEMORY_TOOL
from core.inference import tools as studio_tools
from core.inference.brief_tools import (
    FIELDS,
    SHORT,
    TOOLS_SHARE,
    brief_tools as brief,
    fit_tool_descriptions,
)
from core.inference.browser_agent import BROWSER_TOOLS
from core.inference.computer_use.tool import computer_tool
from core.inference.task_list import TOOL as TASK_LIST
from core.inference.tool_tasks import with_background_tools

EVERY_TOOL = with_background_tools(
    [tool for tool in studio_tools.ALL_TOOLS if tool["function"]["name"] != "view_image"]
    + [
        TASK_LIST,
        studio_tools.READ_SKILL_TOOL,
        studio_tools.CONNECT_APP_TOOL,
        MEMORY_TOOL,
        studio_tools.ASK_USER_TOOL,
    ]
)


def _tokens(tools):
    return len(json.dumps(tools, ensure_ascii = False)) / 4


def _bare(value):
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
    for tool, whole in zip(fitted, EVERY_TOOL):
        text = SHORT.get(tool["function"]["name"])
        assert tool == whole or tool["function"]["description"].startswith(text)


def test_every_short_text_belongs_to_a_tool_and_is_shorter():
    tools = {tool["function"]["name"]: tool for tool in EVERY_TOOL}
    assert set(SHORT) <= set(tools)
    for name, text in SHORT.items():
        assert len(text) < len(" ".join(_descriptions(tools[name])))


def test_connect_app_keeps_its_confirmation_and_privacy_rules_in_small_windows():
    tool = studio_tools.CONNECT_APP_TOOL
    assert tool in fit_tool_descriptions(EVERY_TOOL, 4096)
    text = tool["function"]["description"]
    assert "confirmation card only when asked" in text
    assert "Never ask for or include keys, tokens or passwords" in text


@pytest.mark.parametrize(
    "tool, previous_size",
    [(studio_tools.WEB_SEARCH_TOOL, 1355), (studio_tools.EDIT_FILE_TOOL, 2189)],
)
def test_app_card_fits_the_previous_first_turn_budget(tool, previous_size):
    # JSON size before the card was included, using the same estimate as the window fitter.
    tools = [tool, studio_tools.ASK_USER_TOOL, studio_tools.CONNECT_APP_TOOL]
    assert len(json.dumps(tools, ensure_ascii = False)) <= previous_size


def test_a_short_web_search_says_at_its_fields_what_they_take():
    full = next(tool for tool in EVERY_TOOL if tool["function"]["name"] == "web_search")
    fields = _one_short(full)["parameters"]["properties"]
    # url first: a small model fills in the first field that seems to fit.
    assert list(fields)[0] == "url" and set(fields) == set(
        full["function"]["parameters"]["properties"]
    )
    assert "the user gave" in fields["url"]["description"]
    assert "url instead" in fields["query"]["description"]


def test_more_room_says_more():
    sizes = [
        _tokens(fit_tool_descriptions(EVERY_TOOL, window)) for window in (4096, 10_240, 16_384)
    ]
    assert sizes[0] < sizes[1] < sizes[2]
    assert sizes[1] <= 10_240 * TOOLS_SHARE * 1.05


def test_the_same_window_always_gets_the_same_words():
    assert fit_tool_descriptions(EVERY_TOOL, 4096) == fit_tool_descriptions(EVERY_TOOL, 4096)


def test_a_tool_without_a_short_text_keeps_its_rules():
    others = [computer_tool(), *BROWSER_TOOLS, studio_tools.DEEP_RESEARCH_TOOL]
    assert not {tool["function"]["name"] for tool in others} & set(SHORT)
    assert fit_tool_descriptions([*EVERY_TOOL, *others], 2048)[len(EVERY_TOOL) :] == others


def _one_short(tool):
    short = brief([tool], 1, 100)[0]
    assert short["function"]["description"].startswith(SHORT[tool["function"]["name"]])
    assert _bare(short) == _bare(tool)
    return short["function"]


def test_background_is_explained_only_where_it_is_offered():
    for tool in (studio_tools.PYTHON_TOOL, studio_tools.TERMINAL_TOOL):
        assert "background" not in _one_short(tool)["description"]
        assert "background" in _one_short(with_background_tools([tool])[0])["description"]


def test_a_windows_terminal_still_says_which_shell_it_runs():
    note = studio_tools._ISOLATED_CMD_SHELL_NOTE
    assert _one_short(studio_tools.TERMINAL_TOOL_CMD_ISOLATED)["description"].endswith(note)


@pytest.mark.parametrize(
    "tool, kept",
    [
        (studio_tools.web_search_tool_with_images(), {"image_queries"}),
        (studio_tools.TERMINAL_TOOL_FULL_ACCESS, {"use_host_gh_config"}),
        (MEMORY_TOOL, {"key", "scope"}),
    ],
)
def test_a_parameter_no_short_text_explains_keeps_its_description(tool, kept):
    whole = tool["function"]["parameters"]["properties"]
    short = _one_short(tool)["parameters"]["properties"]
    assert all(short[name] == whole[name] for name in kept)
    told = {*kept, *FIELDS.get(tool["function"]["name"], {})}
    assert {key for key, value in short.items() if "description" in value} == told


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


def test_the_image_tip_stays_beside_a_short_web_search():
    from routes import inference
    tools = [studio_tools.web_search_tool_with_images(), *EVERY_TOOL[1:]]
    for window in (2048, 131_072):
        nudge = inference._build_tool_action_nudge(
            tools = fit_tool_descriptions(tools, window), model_name = "qwen3.5-4b"
        )
        assert inference._TOOL_IMAGES_TIP in nudge


def test_a_model_that_can_open_addresses_is_told_so():
    from routes import inference

    def tips(tools, window):
        return inference._build_tool_action_nudge(
            tools = fit_tool_descriptions(tools, window), model_name = "qwen3.5-4b"
        )

    without = [t for t in EVERY_TOOL if t["function"]["name"] != "web_search"]
    for window in (2048, 131_072):
        assert tips(EVERY_TOOL, window).endswith(inference._TOOL_ADDRESS_TIP)
        assert inference._TOOL_ADDRESS_TIP not in tips(without, window)


def _file_tips(
    *names,
    window = 131_072,
    model = "unsloth/gemma-4-E2B-it-GGUF",
    **where,
):
    from routes import inference
    tools = [tool for tool in EVERY_TOOL if tool["function"]["name"] in names]
    return inference._build_tool_action_nudge(
        tools = fit_tool_descriptions(tools, window), model_name = model, **where
    )


@pytest.mark.parametrize("window", [2048, 131_072])
def test_a_small_model_that_can_run_python_is_told_that_it_can_make_files(window):
    both = _file_tips("python", "terminal", window = window)
    assert "You can create files" in both
    assert all(kind in both for kind in ("Word:", "PDF:", "Excel:", "PowerPoint:"))
    assert "render_html" not in both
    canvas = _file_tips("python", "terminal", "render_html", window = window)
    assert "HTML or SVG: render_html instead." in canvas
    python = _file_tips("python", window = window)
    assert "asks for a Word or PDF file" in python and "terminal" not in python
    assert "create files" not in _file_tips("terminal", "web_search", "render_html", window = window)


@pytest.mark.parametrize("window", [2048, 131_072])
@pytest.mark.parametrize(
    "model",
    ["unsloth/Qwen3.5-9B-GGUF", "unsloth/Qwen4-35B-A3B-GGUF", "Qwen4_35B_A3B_Q4", "my-own-model"],
)
def test_larger_models_make_files_their_own_way(model, window):
    tips = _file_tips("python", "terminal", model = model, window = window)
    assert "create files" not in tips and "openpyxl" not in tips


def test_no_packages_are_asked_for_in_the_users_own_folder():
    tips = _file_tips("python", "terminal", user_folder = True)
    assert "asks for a Word or PDF file" in tips and "openpyxl" not in tips
