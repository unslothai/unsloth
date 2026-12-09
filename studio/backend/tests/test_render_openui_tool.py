# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from core.inference import tools
from core.inference.openui_prompt import OPENUI_TOOL_INSTRUCTIONS
from core.inference.tool_loop_controller import _ONE_SHOT_TOOLS


def test_render_openui_is_a_registered_local_tool():
    names = [tool["function"]["name"] for tool in tools.ALL_TOOLS]
    assert "render_openui" in names
    assert tools.RENDER_OPENUI_TOOL["function"]["parameters"]["required"] == ["ui"]
    assert "OpenUI Lang" in tools.RENDER_OPENUI_TOOL["function"]["description"]
    assert "Stack(" in tools.RENDER_OPENUI_TOOL["function"]["description"]
    assert len(OPENUI_TOOL_INSTRUCTIONS) < 16_000
    assert "undefined" not in OPENUI_TOOL_INSTRUCTIONS


def test_rendering_never_runs_model_output():
    result = tools.execute_tool(
        "render_openui",
        {"ui": 'root = Stack([TextContent("hello")])'},
    )
    assert result.startswith("Rendered OpenUI interface")


def test_empty_and_oversized_payloads_are_refused():
    empty = tools.execute_tool("render_openui", {"ui": "   "})
    assert empty.startswith("Error: render_openui requires a non-empty ui string.")

    oversized = tools.execute_tool(
        "render_openui",
        {"ui": "x" * (tools._OPENUI_MAX_CHARS + 1)},
    )
    assert oversized.startswith("Error: render_openui ui is too large")


def test_render_openui_is_safe_and_one_shot():
    assert tools.is_always_safe_tool("render_openui")
    assert not tools.is_potentially_unsafe_tool_call(
        "render_openui",
        {"ui": 'root = Stack([Button("go", @OpenUrl("https://example.com"))])'},
    )
    assert "render_openui" in _ONE_SHOT_TOOLS
