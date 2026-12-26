# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A training row has to teach the model to stop. Apertus, Reka Flash 3 and LLaVA wrote nothing (or a mistyped token)
after the last answer, and Qwen3 Instruct 2507 opened every answer with an empty think block."""

import pytest

pytest.importorskip("transformers")
tokenizer_utils = pytest.importorskip("unsloth.tokenizer_utils", exc_type = ImportError)

from tokenizers import Tokenizer, models, pre_tokenizers  # noqa: E402
from transformers import PreTrainedTokenizerFast  # noqa: E402

APERTUS = """{{ bos_token }}
{%- set assistant_token = '<|assistant_start|>' -%}
{%- set end_assistant_token = '<|assistant_end|>' -%}
{%- set ns = namespace(in_assistant=false) -%}
{%- for message in messages -%}
    {%- if message.role == 'user' -%}
        {%- if ns.in_assistant -%}{{ end_assistant_token }}{%- set ns.in_assistant = false -%}{%- endif -%}
        {{ '<|user_start|>' + message.content + '<|user_end|>' }}
    {%- else -%}
        {%- set ns.in_assistant = true -%}
        {{ assistant_token + message.content }}
        {%- if message.tool_calls -%}{{ '<|tools_suffix|>' }}{%- endif -%}
    {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {{ assistant_token }}
{%- endif -%}"""
REKA = (
    "{% set merged_messages = messages %}{% for message in merged_messages %}"
    "{{('human' if message['role'] == 'user' else message['role']) + ': ' + message['content']}}"
    "{% if (loop.last and add_generation_prompt and merged_messages[-1]['role'] != 'assistant') or not loop.last %}"
    "{{ ' <sep> ' }}{% endif %}{% endfor %}"
    "{% if add_generation_prompt and merged_messages[-1]['role'] != 'assistant' %}{{ 'assistant:' }}{% endif %}"
)
LLAVA_1_5 = (
    "{% for message in messages %}{{ message['role'].upper() + ': ' }}"
    "{% if message['role'] != 'assistant' %}{{ message['content'] + ' ' }}{% else %}"
    "{% for text in [message['content']] %}{% generation %}{{ text + ' ' }}{% endgeneration %}{% endfor %}{% endif %}"
    "{% endfor %}{% if add_generation_prompt %}{{ 'ASSISTANT:' }}{% endif %}"
)
LLAVA_1_6 = (
    "{% for message in messages %}{% if message['role'] == 'user' %}{{ '[INST] ' + message['content'] + ' [/INST]' }}"
    "{% else %}{{ ' ' + message['content'] + '<\\s> '}}{% endif %}{% endfor %}"
)
QWEN3 = """{%- for message in messages %}
    {%- if message.role == "assistant" %}
        {%- set reasoning_content = message.reasoning_content or '' %}
        {%- if loop.last or (not loop.last and reasoning_content) %}
            {{- '<|im_start|>assistant\\n<think>\\n' + reasoning_content + '\\n</think>\\n\\n' + message.content }}
        {%- else %}
            {{- '<|im_start|>assistant\\n' + message.content }}
        {%- endif %}
    {%- else %}
        {{- '<|im_start|>user\\n' + message.content }}
    {%- endif %}
    {{- '<|im_end|>\\n' }}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\\n' }}
{%- endif %}"""


def _loaded(template, name = "model"):
    core = Tokenizer(models.WordLevel({"<unk>": 0, "<s>": 1, "</s>": 2}, unk_token = "<unk>"))
    core.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object = core, unk_token = "<unk>", bos_token = "<s>", eos_token = "</s>"
    )
    tokenizer.chat_template = template
    tokenizer.name_or_path = name
    return tokenizer_utils._apply_post_load_tokenizer_fixes(tokenizer)


def _chat(*texts):
    return [
        {"role": "assistant" if i % 2 else "user", "content": text} for i, text in enumerate(texts)
    ]


def _text(tokenizer, *texts, **kwargs):
    return tokenizer.apply_chat_template(_chat(*texts), tokenize = False, **kwargs)


@pytest.mark.parametrize(
    "template, first, last",
    [
        (APERTUS, "A<|assistant_end|>", "B<|assistant_end|>"),
        (REKA, "A <sep> human", "B <sep></s>"),
        (LLAVA_1_5, "A USER", "B </s>"),
        (LLAVA_1_6, "A</s> ", "B</s> "),
    ],
    ids = ["apertus", "reka", "llava 1.5", "llava 1.6"],
)
def test_the_last_answer_has_an_end(template, first, last):
    tokenizer = _loaded(template)
    text = _text(tokenizer, "Q", "A", "P", "B")
    assert first in text and text.endswith(last)
    prompt = _text(tokenizer, "Q", "A", "P", add_generation_prompt = True)
    assert text.startswith(prompt) and prompt.rstrip().endswith(
        ("P", "[/INST]", ":", "<|assistant_start|>")
    )
    assert (
        _loaded(tokenizer.chat_template).chat_template == tokenizer.chat_template
    ), "repaired once"


def test_vicuna_writes_its_end_token_once():
    from unsloth.chat_templates import CHAT_TEMPLATES

    template = CHAT_TEMPLATES["vicuna"][0]
    tokenizer = _loaded(template)
    assert tokenizer.chat_template == template
    assert _text(tokenizer, "Q", "A").endswith("ASSISTANT: A</s>")


def test_apertus_ends_a_tool_call_with_its_own_token():
    chat = _chat("Q", "A")
    chat[1]["tool_calls"] = [{"function": {"name": "f", "arguments": {}}}]
    text = _loaded(APERTUS).apply_chat_template(chat, tokenize = False)
    assert text.endswith("A<|tools_suffix|>")


@pytest.mark.parametrize(
    "name",
    ["unsloth/Qwen3-4B-Instruct-2507", "unsloth/qwen3-30b-a3b-instruct-2507-unsloth-bnb-4bit"],
)
def test_qwen3_instruct_2507_does_not_open_with_an_empty_think_block(name):
    tokenizer = _loaded(QWEN3, name)
    text = _text(tokenizer, "Q", "A")
    assert text == "<|im_start|>user\nQ<|im_end|>\n<|im_start|>assistant\nA<|im_end|>\n"
    chat = _chat("Q", "A")
    chat[1]["reasoning_content"] = "R"
    assert "<think>\nR\n</think>\n\nA" in tokenizer.apply_chat_template(chat, tokenize = False)


@pytest.mark.parametrize("name", ["unsloth/Qwen3-30B-A3B-Thinking-2507", "unsloth/Qwen3-8B"])
def test_qwen3_models_that_think_keep_their_block(name):
    assert _loaded(QWEN3, name).chat_template == QWEN3
