# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import json

import pytest
from datasets import Dataset

from utils.datasets import format_dataset


def _conversation(
    prompt,
    completion,
    mapping,
    streaming = False,
):
    data = Dataset.from_dict({"prompt": [prompt], "completion": [completion]})
    if streaming:
        data = data.to_iterable_dataset()
    result = format_dataset(data, custom_format_mapping = mapping)
    return next(iter(result["dataset"]))["conversations"]


_MAPPING = {"prompt": "user", "completion": "assistant"}


@pytest.mark.parametrize("mapping", [None, _MAPPING])
@pytest.mark.parametrize("streaming", [False, True])
def test_json_chat_cells_keep_turn_boundaries(mapping, streaming):
    history = [
        {"role": "user", "content": "Capital of France?"},
        {"role": "assistant", "content": "Paris"},
        {"role": "user", "content": "And Italy?"},
    ]
    answer = [{"role": "assistant", "content": "Rome"}]
    assert (
        _conversation("  " + json.dumps(history), json.dumps(answer) + "\n", mapping, streaming)
        == history + answer
    )


@pytest.mark.parametrize("streaming", [False, True])
def test_json_message_role_overrides_completion_column_role(streaming):
    target = [{"role": "user", "content": "example"}]
    assert _conversation("Copy this", json.dumps(target), _MAPPING, streaming) == [
        {"role": "user", "content": "Copy this"},
        *target,
    ]


def test_json_sharegpt_with_plain_completion():
    prompt = '[{"from":"human","value":"Hi"}]'
    assert _conversation(prompt, "Hello", _MAPPING) == [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello"},
    ]


def test_json_completion_keeps_tool_calls():
    call = {"type": "function", "function": {"name": "weather", "arguments": "{}"}}
    reply = {"role": "assistant", "content": None, "tool_calls": [call]}
    assert _conversation("Weather?", json.dumps([reply]), _MAPPING)[-1] == reply


@pytest.mark.parametrize(
    "text",
    [
        "[]",
        "[1, 2]",
        '[{"role":"user","content":"Hi"}, 1]',
        '[{"role":"user","content":"Hi"}, {"role":"assistant"}]',
        '[{"from":[],"value":"Hi"}]',
        '[{"role":"user","content":}]',
        '[{"role":"manager","content":"sales"}]',
        '[{"type":"text","text":"Hi"}]',
        '{"role":"user","content":"Hi"}',
    ],
)
def test_non_chat_json_stays_literal(text):
    assert _conversation("Copy this", text, _MAPPING)[-1] == {
        "role": "assistant",
        "content": text,
    }
