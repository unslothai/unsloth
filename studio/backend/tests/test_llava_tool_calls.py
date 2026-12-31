# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Chats that place their pictures by index keep the tool calls and tools of the row."""

import json

import pytest
from datasets import Dataset
from PIL import Image

from utils.datasets import format_and_template_dataset

_TOOLS = [{"type": "function", "function": {"name": "zoom", "parameters": {}}}]
_CALL = {"id": "call1", "type": "function", "function": {"name": "zoom", "arguments": {"x": 1}}}


class _Template:
    """Renders tool calls, or refuses them like Llama 3.2 Vision's template."""

    chat_template = "x"

    def __init__(self, takes_tools):
        self.takes_tools = takes_tools

    def apply_chat_template(
        self,
        turns,
        tools = None,
        **kwargs,
    ):
        if not self.takes_tools and (tools or any(turn.get("tool_calls") for turn in turns)):
            raise ValueError("no tools")
        text = json.dumps(tools)
        for turn in turns:
            parts = (
                turn["content"]
                if isinstance(turn["content"], list)
                else [{"text": turn["content"]}]
            )
            text += "".join(part.get("text") or "<image>" for part in parts)
            text += json.dumps(turn.get("tool_calls"))
        return text


def _rows(content, **extra):
    messages = [
        {"role": "user", "content": [{"type": "image", "index": 1}, {"type": "text", "text": "?"}]},
        {"role": "assistant", "tool_calls": [_CALL], **content},
        {"role": "tool", "tool_call_id": "call1", "content": [{"type": "image", "index": 0}]},
        {"role": "assistant", "content": [{"type": "text", "text": "Red."}], **extra},
    ]
    pictures = [Image.new("RGB", (2, 2), color) for color in ("red", "blue")]
    return Dataset.from_list(
        [{"messages": messages, "images": pictures, "tools": json.dumps(_TOOLS)}]
    )


def _converted(rows, tokenizer = None):
    result = format_and_template_dataset(rows, model_name = "vlm", tokenizer = tokenizer, is_vlm = True)
    assert result["success"], result.get("errors")
    assert result["detected_format"] == "vlm_messages_llava"
    (row,) = result["dataset"]
    return row


@pytest.mark.parametrize("content", [{"content": []}, {"content": None}, {}])
@pytest.mark.parametrize("stream", [False, True])
def test_calls_stay_with_their_indexed_pictures(content, stream):
    rows = _rows(content, reasoning_content = "Rust.")
    row = _converted(rows.to_iterable_dataset() if stream else rows)
    assert row["tools"] == _TOOLS
    user, call, answer, last = row["messages"]
    assert user["content"][0]["image"].getpixel((0, 0)) == (0, 0, 255)
    assert (call["content"], call["tool_calls"]) == ([], [_CALL])
    assert answer["tool_call_id"] == "call1"
    assert answer["content"][0]["image"].getpixel((0, 0)) == (255, 0, 0)
    assert last["reasoning_content"] == "Rust."


@pytest.mark.parametrize("takes_tools", [True, False])
def test_a_template_without_tools_gets_plain_turns(takes_tools):
    row = _converted(_rows({"content": []}), _Template(takes_tools))
    assert ("tools" in row) == any("tool_calls" in turn for turn in row["messages"]) == takes_tools


class _Alternating(_Template):
    """Refuses tools and any chat that does not alternate, like Gemma 3's template."""

    def __init__(self):
        super().__init__(False)

    def apply_chat_template(self, turns, **kwargs):
        roles = [turn["role"] for turn in turns if turn["role"] != "system"]
        if roles != ["user", "assistant"] * (len(roles) // 2):
            raise ValueError("Conversation roles must alternate")
        return super().apply_chat_template(turns, **kwargs)


def _texts(turn):
    return [part.get("text", "<image>") for part in turn["content"]]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("indexed", [True, False])
def test_a_template_without_a_tool_role_gets_results_from_the_user(indexed, stream):
    if stream and not indexed:
        pytest.skip("this format is not streamed")
    calls = [_CALL, {**_CALL, "id": "call2"}]

    def content(text):
        return [{"type": "text", "text": text}] if indexed else text

    start = [{"type": "image", "index": 0}, *content("?")] if indexed else "<image>?"
    messages = [
        {"role": "user", "content": start},
        {"role": "assistant", "content": content(""), "tool_calls": calls},
        {"role": "tool", "content": content("10"), "tool_call_id": "call1"},
        {"role": "tool", "content": content("15"), "tool_call_id": "call2"},
        {"role": "assistant", "content": content("Red.")},
    ]
    row = {"messages": messages, "images": [Image.new("RGB", (2, 2))], "tools": json.dumps(_TOOLS)}
    rows = Dataset.from_list([row, row])
    result = format_and_template_dataset(
        rows.to_iterable_dataset() if stream else rows,
        model_name = "vlm",
        tokenizer = _Alternating(),
        is_vlm = True,
    )
    for row in result["dataset"]:
        assert "tools" not in row
        assert [turn["role"] for turn in row["messages"]] == ["user", "assistant"] * 2
        assert _texts(row["messages"][2]) == ["10\n15"]
    assert sum("tool calls" in warning for warning in result["warnings"]) == 1
    assert "tool calls" in result["dropped_rows_warning"]


def test_a_template_that_takes_the_calls_gives_no_warning():
    result = format_and_template_dataset(
        _rows({"content": []}), model_name = "vlm", tokenizer = _Template(True), is_vlm = True
    )
    assert result["dropped_rows_warning"] is None


def test_a_chat_without_tools_stays_as_it_was():
    rows = _rows({"content": []}).map(
        lambda row: {"messages": [row["messages"][0], row["messages"][3]], "tools": None}
    )
    row = _converted(rows, _Template(False))
    assert [sorted(turn) for turn in row["messages"]] == [["content", "role"]] * 2
    assert row.keys() == {"messages"}


@pytest.mark.parametrize("split", ["vlm_info", "ev_info"])
def test_the_mac_worker_keeps_the_calls(split):
    import inspect

    from core.training import worker

    assert "vlm_messages_llava" in worker._TURN_FIELD_FORMATS
    source = inspect.getsource(worker._run_mlx_training)
    assert f'{split}.get("detected_format") in _TURN_FIELD_FORMATS' in source
    row = _converted(_rows({"content": []}))
    (adapted,) = worker._adapt_for_mlx_vlm([row], turn_fields = True)
    assert adapted["messages"][1]["tool_calls"] == [_CALL] and adapted["tools"] == _TOOLS
