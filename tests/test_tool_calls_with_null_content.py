# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A tool call usually has "content": null. Qwen3, QwQ, Devstral 2507 and Magistral 2507 templates stop on it."""

import copy

import pytest

pytest.importorskip("transformers")
pytest.importorskip("unsloth", exc_type = ImportError)

from tokenizers import Tokenizer, models, pre_tokenizers  # noqa: E402
from transformers import PreTrainedTokenizerFast  # noqa: E402

# Looks into the content, as Qwen3 does.
CALLS = """{%- for message in messages %}
    {%- set content = message.content %}
    {%- if message.role == "assistant" and '</think>' in content %}
        {%- set content = content.split('</think>')[-1] %}
    {%- endif %}
    {{- message.role + ":" + content }}
    {%- for call in message.tool_calls or [] %}{{- "[" + call.function.name + "]" }}{%- endfor %}
    {{- "|" }}
{%- endfor %}
"""
NO_CALLS = "{%- for m in messages %}{{- m.role + ':' + m.content + '|' }}{%- endfor %}"
READS_NULL = "{%- for m in messages %}{{- m.role + (':' if m.content is string else '=null') + '|' }}{%- endfor %}"
FUNCTION = {"name": "f", "description": "d", "parameters": {"type": "object", "properties": {}}}
TOOLS = [{"type": "function", "function": FUNCTION}]


def _render(template, *rows, **kwargs):
    core = Tokenizer(models.WordLevel({"<unk>": 0}, unk_token = "<unk>"))
    core.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object = core, unk_token = "<unk>")
    tokenizer.chat_template = template
    before = copy.deepcopy(rows)
    text = tokenizer.apply_chat_template(list(rows), tokenize = False, **kwargs)
    assert rows == before, "the caller's rows are not changed"
    return text


def _row(**content):
    call = {"id": "abcdefghi", "type": "function", "function": {"name": "f", "arguments": {}}}
    return [
        {"role": "user", "content": "Q"},
        {"role": "assistant", "tool_calls": [call], **content},
        {"role": "tool", "content": "R", "tool_call_id": "abcdefghi"},
        {"role": "assistant", "content": "A"},
    ]


@pytest.mark.parametrize("tools", [None, TOOLS], ids = ["no tools", "tools"])
@pytest.mark.parametrize("content", [{"content": None}, {}], ids = ["null", "missing"])
def test_a_call_without_content_renders(content, tools):
    want = "user:Q|assistant:[f]|tool:R|assistant:A|"
    assert _render(CALLS, _row(**content), _row(content = ""), tools = tools) == [want, want]


@pytest.mark.parametrize("content", [{"content": None}, {}], ids = ["null", "missing"])
def test_a_template_that_joins_string_arguments_renders(content):
    template = CALLS.replace(
        "call.function.name +", "call.function.name + call.function.arguments +"
    )
    row = _row(**content)
    row[1]["tool_calls"][0]["function"]["arguments"] = '{"k": 1}'
    assert _render(template, row) == ['user:Q|assistant:[f{"k": 1}]|tool:R|assistant:A|']


def test_a_template_that_would_drop_the_call_still_stops():
    with pytest.raises(Exception):
        _render(NO_CALLS, _row(content = None))


def test_a_template_that_reads_null_gets_null():
    assert _render(READS_NULL, _row(content = None)) == ["user:|assistant=null|tool:|assistant:|"]


def test_an_answer_without_content_still_stops():
    with pytest.raises(Exception):
        _render(CALLS, [{"role": "user", "content": "Q"}, {"role": "assistant", "content": None}])
