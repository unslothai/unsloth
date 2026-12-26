# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Qwen3.8, Qwen3-VL Thinking and DeepSeek V4.1 write <think></think> before every reply unless the reasoning is a field of its own:
"<think>R</think>A" as content became <think></think><think>R</think>A in the training text."""

import copy

import pytest

pytest.importorskip("transformers")
tokenizer_utils = pytest.importorskip("unsloth.tokenizer_utils", exc_type = ImportError)

from datasets.fingerprint import Hasher  # noqa: E402
from tokenizers import Tokenizer, models, pre_tokenizers  # noqa: E402
from transformers import PreTrainedTokenizerFast  # noqa: E402

ALWAYS_WRAPS = """{%- for message in messages %}
    {%- if message.role == "assistant" %}
        {%- if message.content is string %}{%- set content = message.content %}{%- else %}{%- set content = message.content[0].text %}{%- endif %}
        {%- set reasoning_content = '' %}
        {%- if message.reasoning_content is string %}{%- set reasoning_content = message.reasoning_content %}{%- endif %}
        {{- '<think>\\n' + reasoning_content + '\\n</think>\\n\\n' + content }}
        {%- if message.tool_calls %}{{- "[CALL]" }}{%- endif %}
    {%- else %}
        {{- message.content }}
    {%- endif %}
    {{- "|" }}
{%- endfor %}
{%- if add_generation_prompt %}{{- "<think>\\n" }}{%- endif %}
"""
# Qwen3 and 3.5 look into the content themselves.
READS_CONTENT = ALWAYS_WRAPS.replace(
    "message.reasoning_content %}{%- endif %}",
    "message.reasoning_content %}{%- elif '</think>' in content %}"
    "{%- set reasoning_content = content.split('</think>')[0].split('<think>')[-1].strip('\\n') %}"
    "{%- set content = content.split('</think>')[-1].lstrip('\\n') %}{%- endif %}",
)
PLAIN = (
    "{%- for message in messages %}{{- message.content + '|' }}{%- endfor %}"
    "{%- if add_generation_prompt %}{{- '>' }}{%- endif %}"
)
USER = {"role": "user", "content": "Q"}


def _tokenizer(template):
    core = Tokenizer(models.WordLevel({"<unk>": 0}, unk_token = "<unk>"))
    core.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object = core, unk_token = "<unk>")
    tokenizer.chat_template = template
    return tokenizer


def _render(template, *replies):
    row = [turn for reply in replies for turn in (USER, {"role": "assistant", **reply})]
    before = copy.deepcopy(row)
    text = _tokenizer(template).apply_chat_template(row, tokenize = False)
    assert row == before, "the caller's rows are not changed"
    return text


ONCE = "Q|<think>\nR\n</think>\n\nA|"


@pytest.mark.parametrize(
    "content",
    [
        "<think>R</think>A",
        "<think>\nR\n</think>\n\nA",
        "R\n</think>\n\nA",
        [{"type": "text", "text": "<think>R</think>A"}],
    ],
    ids = ["inline", "with newlines", "opening tag in the prompt", "content parts"],
)
def test_inline_reasoning_is_written_once(content):
    assert _render(ALWAYS_WRAPS, {"content": content}) == ONCE


def test_the_answer_keeps_its_indentation():
    for gap in ("\n\n", ""):
        text = _render(ALWAYS_WRAPS, {"content": f"<think>R</think>{gap}    return 1\n"})
        assert text == "Q|<think>\nR\n</think>\n\n    return 1\n|"
    assert _render(ALWAYS_WRAPS, {"content": "<think>R</think> A"}) == ONCE


def test_every_turn_and_tool_calls():
    call = {
        "content": "<think>R</think>",
        "tool_calls": [{"function": {"name": "f", "arguments": {}}}],
    }
    text = _render(ALWAYS_WRAPS, {"content": "<think>R</think>A"}, call)
    assert text == ONCE + "Q|<think>\nR\n</think>\n\n[CALL]|"


def test_replies_that_are_written_as_they_are_keep_their_reasoning():
    """Qwen3-VL Thinking writes the block only after the last user turn and drops a separate field elsewhere."""
    last_only = ALWAYS_WRAPS.replace(
        "        {{- '<think>\\n' + reasoning_content",
        "        {%- if loop.last and messages|selectattr('role', 'equalto', 'user')|list %}"
        "{{- '<think>\\n' + reasoning_content",
    ).replace(
        "+ content }}\n        {%- if message.tool_calls",
        "+ content }}{%- else %}{{- content }}{%- endif %}\n        {%- if message.tool_calls",
    )
    assert last_only != ALWAYS_WRAPS
    inline = {"content": "<think>R</think>A"}
    assert _render(last_only, inline, inline) == "Q|<think>R</think>A|" + ONCE
    no_user = [{"role": "system", "content": "S"}, {"role": "assistant", **inline}]
    text = _tokenizer(last_only).apply_chat_template(no_user, tokenize = False)
    assert text == "S|<think>R</think>A|"


def test_an_empty_block_is_not_doubled():
    text = _render(ALWAYS_WRAPS, {"content": "<think>\n\n</think>\n\nA"})
    assert text == _render(ALWAYS_WRAPS, {"content": "A"}) == "Q|<think>\n\n</think>\n\nA|"


@pytest.mark.parametrize(
    "reply",
    [
        {"content": "A", "reasoning_content": "R"},
        {"content": "<think>x</think>A", "reasoning_content": "R"},
        {"content": "Write <think> and </think> around it."},
        {"content": "<think>never closed"},
    ],
    ids = ["own field", "both", "tags inside the answer", "unclosed"],
)
def test_other_replies_are_not_changed(reply):
    want = (
        "Q|<think>\n"
        + reply.get("reasoning_content", "")
        + "\n</think>\n\n"
        + reply["content"]
        + "|"
    )
    assert _render(ALWAYS_WRAPS, reply) == want


def test_other_templates_are_not_changed():
    assert _render(READS_CONTENT, {"content": "<think>R</think>A"}) == ONCE
    assert _render(PLAIN, {"content": "<think>R</think>A"}) == "Q|<think>R</think>A|"


def test_rows_cached_before_are_prepared_again(tmp_path):
    after = tokenizer_utils._apply_post_load_tokenizer_fixes(_tokenizer(ALWAYS_WRAPS))
    before = copy.deepcopy(after)
    del before._unsloth_inline_reasoning_split
    assert after.chat_template == ALWAYS_WRAPS
    assert Hasher.hash(before) != Hasher.hash(after)
    after.save_pretrained(str(tmp_path))
    assert "inline_reasoning" not in (tmp_path / "tokenizer_config.json").read_text()
    plain = tokenizer_utils._apply_post_load_tokenizer_fixes(_tokenizer(PLAIN))
    assert "_unsloth_inline_reasoning_split" not in vars(plain), "other models keep their cache"
