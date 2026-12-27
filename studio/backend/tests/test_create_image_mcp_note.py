# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The Create image hint reaches the Unsloth tools server's generate_image, not only the built-in one."""

from __future__ import annotations

import copy

from core.inference.generate_image_tool import _CREATE_IMAGE_NOTE
from routes.inference import _with_create_image_note


def _tool(name: str, description: str) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": {}},
        },
    }


def test_appends_note_to_mcp_generate_image():
    tools = [_tool("mcp__abc__generate_image", "[Studio] Render an image.")]

    out = _with_create_image_note(tools, "abc")

    assert out[0]["function"]["description"] == "[Studio] Render an image." + _CREATE_IMAGE_NOTE
    assert out[0]["function"]["name"] == "mcp__abc__generate_image"
    assert out[0]["function"]["parameters"] == {"type": "object", "properties": {}}


def test_leaves_other_tools_untouched():
    other = _tool("mcp__abc__search", "[Studio] Search.")
    bare = _tool("generate_image", "Built-in image tool.")
    similar = _tool("mcp__abc__generate_image_fast", "[Studio] Fast render.")
    third_party = _tool("mcp__xyz__generate_image", "Another server's image tool.")
    tools = [other, bare, similar, third_party]

    out = _with_create_image_note(tools, "abc")

    assert out[0] is other
    assert out[1] is bare
    assert out[2] is similar
    assert out[3] is third_party


def test_does_not_mutate_input_dicts():
    tools = [_tool("mcp__abc__generate_image", "[Studio] Render an image.")]
    before = copy.deepcopy(tools)

    out = _with_create_image_note(tools, "abc")

    assert tools == before
    assert out[0] is not tools[0]
    assert out[0]["function"] is not tools[0]["function"]


def test_is_idempotent_when_note_already_present():
    tools = [_tool("mcp__abc__generate_image", "[Studio] Render." + _CREATE_IMAGE_NOTE)]

    out = _with_create_image_note(tools, "abc")

    assert out[0] is tools[0]
    assert out[0]["function"]["description"].count(_CREATE_IMAGE_NOTE) == 1
    once = _with_create_image_note([_tool("mcp__abc__generate_image", "[Studio] Render.")], "abc")
    twice = _with_create_image_note(once, "abc")
    assert twice[0]["function"]["description"] == once[0]["function"]["description"]


def test_lists_the_loaded_models_loras_after_the_note():
    from core.inference.generate_image_tool import _ChatLora, mcp_loras_note

    assert mcp_loras_note([]) == ""
    note = mcp_loras_note([_ChatLora("pixel", "Pixel art", 0.8, "pxl style")])
    (out,) = _with_create_image_note([_tool("mcp__abc__generate_image", "Render.")], "abc", note)
    description = out["function"]["description"]
    assert description == "Render." + _CREATE_IMAGE_NOTE + note
    assert "pixel (Pixel art), default weight 0.8" in note and "pxl style" in note
