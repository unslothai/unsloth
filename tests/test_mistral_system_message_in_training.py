# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Mistral v0.3 / Nemo / Codestral templates wrote the system message only when a user turn ends the chat, so training
rows, which end in an answer, lost it."""

import copy

import pytest

pytest.importorskip("transformers")
tokenizer_utils = pytest.importorskip("unsloth.tokenizer_utils", exc_type = ImportError)

from datasets.fingerprint import Hasher  # noqa: E402
from jinja2.sandbox import ImmutableSandboxedEnvironment  # noqa: E402
from tokenizers import Tokenizer, models, pre_tokenizers  # noqa: E402
from transformers import PreTrainedTokenizerFast  # noqa: E402

HEAD = """{%- if messages[0]["role"] == "system" %}
    {%- set system_message = messages[0]["content"] %}
    {%- set loop_messages = messages[1:] %}
{%- else %}
    {%- set loop_messages = messages %}
{%- endif %}
"""
CHECK = """{%- set ns = namespace() %}
{%- set ns.index = 0 %}
{%- for message in loop_messages %}
    {%- set ns.index = ns.index + 1 %}
{%- endfor %}
"""
TURNS = """
{{- bos_token }}
{%- for message in loop_messages %}
    {%- if message["role"] == "user" %}
        {%- if loop.last and system_message is defined %}
            {{- "[INST] " + system_message + "\\n\\n" + message["content"] + "[/INST]" }}
        {%- else %}
            {{- "[INST] " + message["content"] + "[/INST]" }}
        {%- endif %}
    {%- else %}
        {{- " " + message["content"] + eos_token }}
    {%- endif %}
{%- endfor %}
"""
# The v0.3 / Nemo / Mixtral 8x22B template walks the turns twice, the Codestral one once.
TEMPLATES = {"v0.3": HEAD + CHECK + TURNS, "codestral": HEAD + TURNS}


def _tokenizer(template):
    core = Tokenizer(models.WordLevel({"<unk>": 0, "<s>": 1, "</s>": 2}, unk_token = "<unk>"))
    core.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object = core, bos_token = "<s>", eos_token = "</s>", unk_token = "<unk>"
    )
    tokenizer.chat_template = template
    return tokenizer


def _loaded(template):
    return tokenizer_utils._apply_post_load_tokenizer_fixes(_tokenizer(template))


def _row(*texts, system = None):
    turns = [{"role": "system", "content": system}] if system else []
    return turns + [
        {"role": "assistant" if i % 2 else "user", "content": text} for i, text in enumerate(texts)
    ]


@pytest.fixture(params = TEMPLATES)
def template(request):
    return TEMPLATES[request.param]


@pytest.mark.parametrize("loaded", [True, False], ids = ["loaded", "template passed in"])
def test_training_rows_keep_the_system_message(template, loaded):
    tokenizer = _loaded(template) if loaded else _tokenizer(template)
    rows = [_row("same", "A", "same", "B", system = "SYS"), _row("Q", "A")]
    before = copy.deepcopy(rows)
    texts = tokenizer.apply_chat_template(
        rows, tokenize = False, chat_template = None if loaded else template
    )
    assert texts == [
        "<s>[INST] same[/INST] A</s>[INST] SYS\n\nsame[/INST] B</s>",
        "<s>[INST] Q[/INST] A</s>",
    ]
    assert rows == before


def test_a_training_row_starts_with_its_prompt(template):
    tokenizer = _loaded(template)
    row = _row("Q", "A", "R", "B", system = "SYS")
    prompt = tokenizer.apply_chat_template(row[:-1], tokenize = False)
    assert "SYS" in prompt
    assert tokenizer.apply_chat_template(row, tokenize = False).startswith(prompt)


def test_prompts_that_end_in_a_user_turn_are_unchanged(template):
    environment = ImmutableSandboxedEnvironment(trim_blocks = True, lstrip_blocks = True)
    original = environment.from_string(template)
    tokenizer = _loaded(template)
    for row in (_row("Q", system = "SYS"), _row("Q", "A", "Q", system = "SYS"), _row("Q")):
        want = original.render(messages = row, bos_token = "<s>", eos_token = "</s>")
        assert tokenizer.apply_chat_template(row, tokenize = False) == want


def test_a_tool_result_after_the_last_user_turn_keeps_the_system_message(template):
    row = _row("Q", "call", system = "SYS") + [{"role": "tool", "content": "R"}]
    text = _loaded(template).apply_chat_template(row, tokenize = False)
    assert text.startswith("<s>[INST] SYS\n\nQ[/INST]")


def test_saves_and_the_dataset_cache_see_the_repaired_template(template, tmp_path):
    tokenizer = _loaded(template)
    assert Hasher.hash(tokenizer.chat_template) != Hasher.hash(template)
    tokenizer.save_pretrained(str(tmp_path))
    saved = PreTrainedTokenizerFast.from_pretrained(str(tmp_path))
    assert saved.chat_template == tokenizer.chat_template
    assert _loaded(saved.chat_template).chat_template == saved.chat_template, "repaired once"


@pytest.mark.parametrize(
    "other",
    [
        "{{ bos_token }}{% for message in messages %}{{ message.content }}{% endfor %}",
        TEMPLATES["codestral"].replace("loop_messages", "turns"),
    ],
)
def test_other_templates_are_left_alone(other):
    assert _loaded(other).chat_template == other
