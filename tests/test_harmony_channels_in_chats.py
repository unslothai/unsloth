# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Datasets of Harmony transcripts have one message per channel. gpt-oss learned the analysis as a second final answer, and
the developer message after a system message was left out."""

import copy

import pytest

pytest.importorskip("transformers")
tokenizer_utils = pytest.importorskip("unsloth.tokenizer_utils", exc_type = ImportError)

from tokenizers import Tokenizer, models, pre_tokenizers  # noqa: E402
from transformers import PreTrainedTokenizerFast  # noqa: E402
from unsloth.chat_templates import CHAT_TEMPLATES  # noqa: E402

ROW = [
    {"role": "system", "content": "SYSTEM"},
    {"role": "developer", "content": "RULES"},
    {"role": "user", "content": "Question"},
    {"role": "assistant", "channel": "analysis", "content": "THOUGHT"},
    {"role": "assistant", "channel": "final", "content": "ANSWER"},
]
FIELDS = [
    {"role": "developer", "content": "SYSTEM\n\nRULES"},
    ROW[2],
    {"role": "assistant", "thinking": "THOUGHT", "content": "ANSWER"},
]


def _tokenizer(template):
    core = Tokenizer(models.WordLevel({"<unk>": 0}, unk_token = "<unk>"))
    core.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object = core, unk_token = "<unk>")
    tokenizer.chat_template = template
    return tokenizer_utils._apply_post_load_tokenizer_fixes(tokenizer)


def _render(row, **kwargs):
    before = copy.deepcopy(row)
    text = _tokenizer(CHAT_TEMPLATES["gpt-oss"][0]).apply_chat_template(
        row, tokenize = False, **kwargs
    )
    assert row == before, "the caller's rows are not changed"
    return text


def test_a_harmony_transcript_is_one_answer_with_its_thinking():
    text = _render(ROW)
    assert text == _render(FIELDS)
    assert text.count("<|channel|>final<|message|>") == 1
    assert "<|channel|>analysis<|message|>THOUGHT<|end|>" in text and "RULES" in text
    # Datasets fills the missing keys of the other messages with None.
    filled = [{"channel": None, "tool_calls": None, **turn} for turn in ROW]
    assert _render(filled) == text


def test_a_transcript_of_text_blocks_gives_the_same_text():
    blocks = [{**turn, "content": [{"type": "text", "text": turn["content"]}]} for turn in ROW]
    assert _render(blocks) == _render(ROW)


def test_the_analysis_before_a_tool_call_is_not_an_answer():
    call = {"type": "function", "function": {"name": "find", "arguments": {"city": "Rome"}}}
    calling = {"role": "assistant", "channel": "commentary", "tool_calls": [call]}
    row = [ROW[2], {"role": "assistant", "channel": "analysis", "content": "PLAN"}, calling]
    text = _render(row)
    assert "<|channel|>analysis<|message|>PLAN<|end|><|start|>assistant to=functions.find" in text
    assert "<|channel|>final<|message|>" not in text
    assert _render([*row[:2], {**calling, "content": ""}]) == text
    # The template leaves out the reasoning of a call once an answer follows.
    done = _render([*row, {"role": "tool", "content": "RESULT"}, *ROW[3:]])
    assert "PLAN" not in done and done.count("<|channel|>final<|message|>") == 1
    # It refuses a call with content and thinking.
    spoken = [*row[:2], {**calling, "content": "Let me look."}]
    from unsloth.import_fixes import _harmony_messages_as_fields

    assert _harmony_messages_as_fields(spoken) == spoken


def test_an_empty_system_message_adds_no_blank_lines():
    empty = [{"role": "system", "content": ""}, *ROW[1:]]
    assert _render(empty) == _render(ROW[1:])


def test_the_prompt_holds_both_instructions():
    prompt = _render(ROW[:3], add_generation_prompt = True)
    assert "SYSTEM\n\nRULES" in prompt and _render(ROW).startswith(prompt)


@pytest.mark.parametrize("row", [ROW[1:3], ROW[2:3], FIELDS, [ROW[2], ROW[4]]])
def test_other_rows_stay_as_they_are(row):
    from unsloth.import_fixes import _harmony_messages_as_fields
    assert _harmony_messages_as_fields(row) == row


def test_other_templates_keep_the_messages():
    template = (
        "{%- for m in messages %}{{- (m.channel or '') + '=' + m.content + '|' }}{%- endfor %}"
    )
    text = _tokenizer(template).apply_chat_template(ROW, tokenize = False)
    assert text == "=SYSTEM|=RULES|=Question|analysis=THOUGHT|final=ANSWER|"


@pytest.mark.parametrize(
    "read", ["message.channel", "message['channel']", 'message.get("channel")']
)
def test_a_gpt_oss_template_that_reads_channels_keeps_the_messages(read):
    template = (
        "{%- for message in messages %}{{- message.role + '=' + (" + read + " or '') + '|' }}"
        "{%- if message.thinking %}{{- '<|channel|>analysis<|message|>' + message.thinking }}"
        "{%- endif %}{%- endfor %}"
    )
    text = _tokenizer(template).apply_chat_template(ROW, tokenize = False)
    assert text == "system=|developer=|user=|assistant=analysis|assistant=final|"


def test_rows_prepared_before_are_prepared_again():
    assert "_unsloth_harmony_channels" in vars(_tokenizer(CHAT_TEMPLATES["gpt-oss"][0]))
    assert "_unsloth_harmony_channels" not in vars(_tokenizer("{{- messages[0].content }}"))
