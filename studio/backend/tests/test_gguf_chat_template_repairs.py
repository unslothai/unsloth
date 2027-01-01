# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import sys
from pathlib import Path

import pytest

jinja2 = pytest.importorskip("jinja2")

BACKEND = Path(__file__).resolve().parent.parent
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

import core._chat_template_repairs as template_repairs  # noqa: E402
import core.inference.llama_cpp as llama_cpp  # noqa: E402

PHI4_REASONING = (
    "{% if messages[0]['role'] != 'system' %}{{'<|im_start|>system<|im_sep|>FIXED<|im_end|>'}}{% endif %}"
    "{% for message in messages %}{% if messages[0]['role'] == 'system' %}"
    "{{'<|im_start|>system<|im_sep|>FIXED<|im_end|>'}}"
    "{% elif message['role'] == 'user' %}{{'<|im_start|>user<|im_sep|>' + message['content'] + '<|im_end|>'}}"
    "{% elif message['role'] == 'assistant' %}{{'<|im_start|>assistant<|im_sep|>' + message['content'] + '<|im_end|>'}}"
    "{% endif %}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant<|im_sep|>' }}{% endif %}"
)
MISTRAL_V3 = """{%- if messages[0]['role'] == 'system' %}
    {%- set system_message = messages[0]['content'] %}
    {%- set loop_messages = messages[1:] %}
{%- else %}
    {%- set loop_messages = messages %}
{%- endif %}
{{- bos_token }}
{%- for message in loop_messages %}
    {%- if message['role'] == 'user' %}
        {%- if loop.last and system_message is defined %}
            {{- '[INST] ' + system_message + '\\n\\n' + message['content'] + '[/INST]' }}
        {%- else %}
            {{- '[INST] ' + message['content'] + '[/INST]' }}
        {%- endif %}
    {%- elif message['role'] == 'assistant' %}
        {{- ' ' + message['content'] + eos_token }}
    {%- elif message['role'] == 'tool' %}
        {{- '[TOOL_RESULTS] ' + message['content'] + '[/TOOL_RESULTS]' }}
    {%- endif %}
{%- endfor %}"""
CHAT = [
    {"role": "system", "content": "Answer in French."},
    {"role": "user", "content": "What is 2+2?"},
    {"role": "assistant", "content": "Quatre."},
    {"role": "user", "content": "And 3+3?"},
]


@pytest.fixture(autouse = True)
def _no_template_in_the_environment(monkeypatch):
    for name in ("LLAMA_ARG_CHAT_TEMPLATE", "LLAMA_ARG_CHAT_TEMPLATE_FILE", "LLAMA_ARG_JINJA"):
        monkeypatch.delenv(name, raising = False)


def _launched_with(
    embedded,
    override = None,
    extra_args = None,
):
    backend = llama_cpp.LlamaCppBackend.__new__(llama_cpp.LlamaCppBackend)
    backend._chat_template = embedded
    backend._model_identifier = "/models/my-copy.gguf"
    return backend._effective_chat_template(override, extra_args)


def _render(template, messages):
    return (
        jinja2.Environment()
        .from_string(template)
        .render(messages = messages, add_generation_prompt = True, bos_token = "<s>", eos_token = "</s>")
    )


def test_phi_4_reasoning_sees_the_chat_when_there_is_a_system_message():
    assert "2+2" not in _render(PHI4_REASONING, CHAT)
    text = _render(_launched_with(PHI4_REASONING), CHAT)
    assert text == (
        "<|im_start|>system<|im_sep|>FIXED<|im_end|><|im_start|>user<|im_sep|>What is 2+2?<|im_end|>"
        "<|im_start|>assistant<|im_sep|>Quatre.<|im_end|><|im_start|>user<|im_sep|>And 3+3?<|im_end|>"
        "<|im_start|>assistant<|im_sep|>"
    )
    assert text == _render(PHI4_REASONING, CHAT[1:])


def test_mistral_v3_keeps_the_system_message_after_a_tool_result():
    chat = [*CHAT[:2], {"role": "assistant", "content": "call"}, {"role": "tool", "content": "4"}]
    assert "French" not in _render(MISTRAL_V3, chat)
    repaired = _launched_with(MISTRAL_V3)
    assert _render(repaired, chat).startswith("<s>[INST] Answer in French.\n\nWhat is 2+2?[/INST]")
    for prompt in (CHAT, CHAT[1:], CHAT[:2]):
        assert _render(repaired, prompt) == _render(MISTRAL_V3, prompt)


def test_our_qwen36_copies_write_json_in_tool_calls(monkeypatch):
    import hashlib

    wrong = f"{{%- set args_value = {template_repairs._QWEN36_PYTHON_ARGUMENT} %}}"
    assert _launched_with(wrong) is None
    template_repairs.repaired_prompt_template.cache_clear()
    ours = hashlib.sha256(wrong.encode()).hexdigest()
    monkeypatch.setattr(template_repairs, "_QWEN36_SHA256", ours)
    assert template_repairs._QWEN36_JSON_ARGUMENT in _launched_with(wrong)
    # Any other text, as in Qwen3.5 and Ornith, writes True on purpose.
    assert _launched_with(wrong + " ") is None


def test_other_templates_are_not_touched():
    assert _launched_with("{% for m in messages %}{{ m.content }}{% endfor %}") is None
    assert _launched_with(None) is None


def test_a_template_of_the_user_wins(monkeypatch):
    assert _launched_with(PHI4_REASONING, override = PHI4_REASONING) == PHI4_REASONING
    monkeypatch.setenv("LLAMA_ARG_CHAT_TEMPLATE_FILE", "mine.jinja")
    assert _launched_with(PHI4_REASONING) is None


def test_the_repairs_load_without_importing_unsloth():
    import subprocess
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); from core._chat_template_repairs import repaired_prompt_template;"
        "assert repaired_prompt_template('x') == 'x'; assert not {'torch', 'unsloth', 'transformers'} & set(sys.modules)"
    )
    subprocess.run([sys.executable, "-c", code, str(BACKEND)], check = True)
