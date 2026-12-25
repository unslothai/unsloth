# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""How a model names a point for browser_click, browser_move_mouse and browser_drag."""

import base64
import io
import types

import pytest

from core.inference import browser_agent
from state import browser_actions
from utils.account_context import current_account_id


def _png(width, height):
    from PIL import Image

    out = io.BytesIO()
    Image.new("RGB", (width, height), "white").save(out, format = "PNG")
    return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode()


@pytest.fixture
def tab(monkeypatch):
    """execute_browser_tool with a tab that answers at once, and the requests it was sent."""
    sent = []
    state = types.SimpleNamespace(sent = sent, size = (800, 600))

    def post(event):
        request = event["browser_action"]
        sent.append(request)
        slot = browser_actions._pending[request["id"]]
        slot["result"] = {"ok": True, "text": "page", "image": _png(*state.size)}
        slot["event"].set()

    def act(name, arguments, chat_id):
        return browser_agent.execute_browser_tool(
            name, arguments, output_callback = post, session_id = "project", chat_id = chat_id
        )

    monkeypatch.setattr(browser_actions, "_points", type(browser_actions._points)())
    state.act = act
    return state


def test_a_grid_model_points_across_the_screenshot_and_the_tab_still_gets_pixels(tab):
    browser_actions.set_point_grid(current_account_id(), "chat", True)
    assert "browser_screenshot first" in tab.act("browser_click", {"x": 500, "y": 500}, "chat")
    assert tab.sent == []
    shown = tab.act("browser_screenshot", {}, "chat")
    assert "0 to 1000" in shown and "800x600" not in shown
    tab.act("browser_click", {"x": 500, "y": 250}, "chat")
    assert (tab.sent[-1]["x"], tab.sent[-1]["y"]) == (400.0, 150.0)
    tab.act("browser_drag", {"ref": "r1", "to_x": 1000, "to_y": 0}, "chat")
    last = tab.sent[-1]
    assert (last["ref"], last["to_x"], last["to_y"]) == ("r1", 799, 0.0)
    assert "0 to 1000" in tab.act("browser_click", {"x": 1200, "y": 5}, "chat")
    tab.act("browser_click", {"ref": "r7"}, "chat")
    assert tab.sent[-1]["ref"] == "r7"


def test_chats_of_one_project_each_point_as_their_own_model_does(tab):
    browser_actions.set_point_grid(current_account_id(), "chat", True)
    tab.act("browser_screenshot", {}, "chat")
    assert "800x600" in tab.act("browser_screenshot", {}, "other")
    tab.act("browser_click", {"x": 500, "y": 250}, "other")
    assert (tab.sent[-1]["x"], tab.sent[-1]["y"]) == (500, 250)


def test_a_grid_model_reads_the_screenshot_a_pixel_model_took_last(tab):
    account = current_account_id()
    browser_actions.set_point_grid(account, "chat", True)
    tab.act("browser_screenshot", {}, "chat")
    browser_actions.set_point_grid(account, "chat", False)
    tab.size = (400, 300)
    tab.act("browser_screenshot", {}, "chat")
    browser_actions.set_point_grid(account, "chat", True)
    tab.act("browser_click", {"x": 500, "y": 500}, "chat")
    assert (tab.sent[-1]["x"], tab.sent[-1]["y"]) == (200.0, 150.0)


def test_the_rule_a_model_reads_follows_how_it_points():
    def rules(grid):
        return [
            tool["function"]["description"]
            for tool in browser_agent.browser_tools(grid)
            if "x" in tool["function"]["parameters"]["properties"]
        ]

    assert len(rules(False)) == len(rules(True)) == 3
    assert all("are pixels in the latest" in rule for rule in rules(False))
    assert all("0 to 1000" in rule and "pixels" not in rule for rule in rules(True))
    assert browser_agent.browser_tools() is browser_agent.BROWSER_TOOLS


@pytest.mark.parametrize(
    "model, encoder, sees, grid",
    [
        ("unsloth/Qwen3.5-9B-GGUF", "qwen3vl_merger", True, True),
        ("unsloth/Qwen2.5-VL-7B-Instruct-GGUF", "qwen2.5vl_merger", True, False),
        ("claude-sonnet-4-5", None, True, False),
        ("unsloth/Qwen3.5-9B-GGUF", "qwen3vl_merger", False, False),
    ],
)
def test_the_offer_fixes_how_the_chat_names_a_point(monkeypatch, model, encoder, sees, grid):
    from routes.inference import _browser_points_on_grid

    monkeypatch.setattr(browser_actions, "_points", type(browser_actions._points)())
    payload = types.SimpleNamespace(model = model, thread_id = "t", session_id = "s")
    # Left on the grid by an earlier model of the same chat.
    browser_actions.set_point_grid(current_account_id(), "t", True)
    assert _browser_points_on_grid(payload, encoder, sees) is grid
    assert browser_actions.points_of(current_account_id(), "t")[0] is grid
