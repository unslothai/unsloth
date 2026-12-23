# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A turn's reasoning reaches the chat template whichever common field name the dataset uses."""

import copy

import pytest

pytest.importorskip("transformers")
from test_gemma4_string_tool_arguments import _template, _tokenizer, fixed  # noqa: E402, F401

FIELDS = ("reasoning_content", "thinking", "reasoning")
NATIVE = {
    "qwen3_template": "reasoning_content",
    "qwen3_thinking_template": "reasoning_content",
    "gemma4_template": "reasoning_content",
    "gemma4_thinking_template": "reasoning_content",
    "gptoss_template": "thinking",
}
USER = {"role": "user", "content": "2+2?"}
TOOL_CALL = [{"id": "c1", "type": "function", "function": {"name": "add", "arguments": {"a": 2}}}]


def _answer(content = "4.", **fields):
    return {"role": "assistant", "content": content, **fields}


def _render(template, messages, **kwargs):
    return _tokenizer(template).apply_chat_template(messages, tokenize = False, **kwargs)


@pytest.mark.parametrize("name", NATIVE)
@pytest.mark.parametrize("field", FIELDS)
@pytest.mark.parametrize("others", [None, ""])
def test_reasoning_is_rendered_from_any_field(fixed, name, field, others):  # noqa: F811
    template = _template(name)
    expected = _render(template, [USER, _answer(**{NATIVE[name]: "Add them."})])
    assert expected.count("Add them.") == 1
    assert _render(template, [USER, _answer(**{field: "Add them."})]) == expected
    row = {**dict.fromkeys(FIELDS, others), field: "Add them."}
    assert _render(template, [USER, _answer(**row)]) == expected


@pytest.mark.parametrize("name", NATIVE)
def test_dataset_with_mixed_field_names(fixed, name):  # noqa: F811
    datasets = pytest.importorskip("datasets")
    rows = [{"messages": [USER, _answer(**{field: f"Used {field}."})]} for field in FIELDS]
    data = datasets.Dataset.from_list(rows)
    before = copy.deepcopy(data[:]["messages"])
    messages = data[:]["messages"]
    rendered = _render(_template(name), messages)
    assert [text.count(f"Used {field}.") for field, text in zip(FIELDS, rendered)] == [1, 1, 1]
    assert messages == before


@pytest.mark.parametrize("name", NATIVE)
def test_everything_else_renders_as_before(fixed, name):  # noqa: F811
    template = _template(name)
    plain = _render(template, [USER, _answer()])
    assert _render(template, [USER, _answer(**dict.fromkeys(FIELDS))]) == plain
    # Reasoning of earlier turns is still dropped.
    chat = [USER, _answer(), USER]
    old = [USER, _answer(reasoning = "Old."), USER]
    for messages, reference in ((old, chat), (old + [_answer()], chat + [_answer()])):
        generate = len(messages) == 3
        assert _render(template, messages, add_generation_prompt = generate) == _render(
            template, reference, add_generation_prompt = generate
        )
    # The field the template reads is never overwritten.
    native = {NATIVE[name]: "Native."}
    other = "thinking" if NATIVE[name] == "reasoning_content" else "reasoning"
    assert _render(template, [USER, _answer(**native, **{other: "Other."})]) == _render(
        template, [USER, _answer(**native)]
    )


def test_inline_reasoning_is_not_rendered_twice(fixed):  # noqa: F811
    message = _answer("<think>\nAdd them.\n</think>\n\n4.", reasoning_content = None)
    conversations = [[USER, {**message, "thinking": "Add them."}]]
    fields = ("reasoning_content",)
    assert fixed._reasoning_under_template_names(conversations, fields) is conversations
    parts = [{"type": "text", "text": message["content"]}]
    conversations = [[USER, {**message, "content": parts, "thinking": "Add them."}]]
    assert fixed._reasoning_under_template_names(conversations, fields) is conversations


def test_gpt_oss_tool_call_with_text_is_left_alone(fixed):  # noqa: F811
    # The template raises when a tool call has both content and thinking.
    call = _answer("Calling add.", tool_calls = TOOL_CALL, reasoning = "Add them.")
    conversations = [[USER, call]]
    assert fixed._reasoning_under_template_names(conversations, ("thinking",)) is conversations
    call["content"] = ""
    assert "Add them." in _render(_template("gptoss_template"), [USER, call])


def test_only_fields_the_template_reads_are_filled(fixed):  # noqa: F811
    read = fixed._reasoning_fields_read_by
    assert read("{% if enable_thinking %}Reasoning: low, show thinking{% endif %}") == ()
    assert read("{{ m.get('reasoning') }}{{ m['thinking'] }}") == ("thinking", "reasoning")
    assert read("{% for m in messages %}{{ m | tojson }}{% endfor %}") == ()
