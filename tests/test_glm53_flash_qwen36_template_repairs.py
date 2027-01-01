# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""At load, GLM-5.3-Flash and Qwen3.6 get what the template of their maker writes. Hub files are pinned by commit."""

import pytest

from unsloth._chat_template_repairs import repaired_model_template


GLM = "unsloth/GLM-5.3-Flash"
QWEN = "unsloth/Qwen3.6-27B"
PINNED = {
    "glm wrong": ("zai-org/GLM-5.3-Flash", "c5b82b63e37b10546e7ac2eae571fd8d099ae898"),
    "glm right": ("zai-org/GLM-5.3-Flash", "46a050bec13002ad29ee795c16e61cf4fa3c4a9c"),
    "qwen wrong": ("unsloth/Qwen3.6-27B", "c7d3d676ae77b6ae969f875aec68ed2daad7118c"),
    "qwen right": ("Qwen/Qwen3.6-27B", "8f33b98937c6031bb49e713dee3e8e185aafd26f"),
}
PICTURE, TEXT = {"type": "image"}, {"type": "text", "text": "Q"}
THINKS = [
    {"role": "user", "content": "Q"},
    {"role": "assistant", "content": "A1", "reasoning_content": "T1"},
    {"role": "user", "content": "Q2"},
    {"role": "assistant", "content": "A2", "reasoning_content": "T2"},
]
CALL = {
    "name": "f",
    "arguments": {"a": True, "b": None, "c": 1.5, "d": "True", "e": [1, None], "f": {"g": False}},
}
CALLS = [
    {"role": "user", "content": "Q"},
    {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"id": "1", "type": "function", "function": CALL}],
    },
    {"role": "tool", "tool_call_id": "1", "name": "f", "content": "R"},
]
TOOLS = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]


def _template(name):
    from huggingface_hub import hf_hub_download

    repo, commit = PINNED[name]
    try:
        path = hf_hub_download(repo, "chat_template.jinja", revision = commit)
    except Exception as e:
        pytest.skip(f"{repo} unavailable: {e}")
    with open(path, encoding = "utf-8") as file:
        return file.read()


def _render(
    template,
    messages,
    tools = None,
):
    from transformers.utils.chat_template_utils import render_jinja_template
    return render_jinja_template([messages], tools = tools, chat_template = template)[0][0]


@pytest.mark.parametrize(
    "messages, tools, was_wrong",
    [
        ([{"role": "user", "content": [PICTURE, TEXT]}], None, True),
        ([{"role": "user", "content": [PICTURE, TEXT, PICTURE, TEXT]}], None, True),
        ([{"role": "user", "content": [{"type": "video"}, {"type": "audio"}, TEXT]}], None, True),
        (THINKS, None, True),
        (CALLS, TOOLS, False),
        (THINKS[:2], None, False),
    ],
    ids = ["picture", "two pictures", "video and audio", "earlier reasoning", "tool call", "text"],
)
def test_glm53_flash_sees_pictures_and_keeps_reasoning(messages, tools, was_wrong):
    wrong, right = _template("glm wrong"), _template("glm right")
    repaired = repaired_model_template(wrong, GLM)
    assert _render(repaired, messages, tools) == _render(right, messages, tools)
    assert (_render(wrong, messages, tools) != _render(right, messages, tools)) == was_wrong
    assert repaired_model_template(repaired, GLM) == repaired
    assert repaired_model_template(right, GLM) == right


def test_glm_models_without_eyes_keep_their_reminder():
    wrong = _template("glm wrong")
    assert repaired_model_template(wrong, "unsloth/GLM-5.3") == wrong


def test_qwen36_tool_calls_write_json():
    wrong, right = _template("qwen wrong"), _template("qwen right")
    repaired = repaired_model_template(wrong, QWEN)
    assert _render(repaired, CALLS, TOOLS) == _render(right, CALLS, TOOLS)
    assert "<parameter=a>\ntrue\n" in _render(repaired, CALLS, TOOLS)
    assert "<parameter=a>\nTrue\n" in _render(wrong, CALLS, TOOLS)
    assert _render(repaired, THINKS) == _render(wrong, THINKS)
    assert repaired_model_template(right, QWEN) == right


def test_qwen35_writes_python_values_as_trained():
    template = _template("qwen wrong").replace("preserve_thinking", "other")
    assert repaired_model_template(template, "unsloth/Qwen3.5-27B") == template


def test_a_processor_is_repaired_by_the_name_of_its_tokenizer():
    from types import SimpleNamespace

    from unsloth.tokenizer_utils import _repair_chat_template

    wrong = _template("glm wrong")
    inner = SimpleNamespace(chat_template = wrong, name_or_path = GLM)
    processor = SimpleNamespace(chat_template = wrong, tokenizer = inner)
    _repair_chat_template(processor)
    assert processor.chat_template == inner.chat_template != wrong
