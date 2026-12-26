# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import ast
import os
import re
import runpy

import jinja2
import pytest

UNSLOTH_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "unsloth")
OLLAMA_TEMPLATES = runpy.run_path(os.path.join(UNSLOTH_DIR, "ollama_template_mappers.py"))[
    "OLLAMA_TEMPLATES"
]


def _hf_template(name):
    with open(os.path.join(UNSLOTH_DIR, "chat_templates.py"), encoding = "utf-8") as f:
        tree = ast.parse(f.read())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == name for t in node.targets
        ):
            return ast.literal_eval(node.value)
    raise KeyError(name)


def _template_body(modelfile):
    return re.search(r'TEMPLATE """(.*?)"""', modelfile, re.S).group(1)


@pytest.mark.parametrize(
    "name, official_tail",
    [
        # https://ollama.com/library/qwen3/blobs/53e4ea15e8f5
        ("qwen3-instruct", "<|im_start|>assistant\n{{ end }}\n{{- end }}"),
        # https://ollama.com/library/gemma3:270m/blobs/4b19ac7dd2fb
        ("gemma3-270m", "<end_of_turn>\n{{ end }}\n{{- end }}\n{{- end }}"),
        # https://ollama.com/library/codestral:latest/blobs/51707752a87c
        ("codestral", "{{- if .Response }}</s>\n{{- end }}"),
        # https://ollama.com/library/nemotron:latest/blobs/4863fe3335f3
        ("llama-31-nemotron", "{{ end }}\n{{- end }}\n{{- end }}"),
    ],
)
def test_template_ends_like_official_blob(name, official_tail):
    body = _template_body(OLLAMA_TEMPLATES[name])
    assert body.endswith(official_tail), repr(body[-80:])


@pytest.mark.parametrize(
    "name, hf_template, role_marker",
    [
        ("qwen3-instruct", "qwen3_instruct_template", "<|im_start|>assistant"),
        ("gemma3-270m", "gemma3_template", "<start_of_turn>model"),
    ],
)
def test_generation_prompt_matches_fine_tuning_template(name, hf_template, role_marker):
    messages = [{"role": "user", "content": "Hi"}]
    hf_prompt = (
        jinja2.Environment()
        .from_string(_hf_template(hf_template))
        .render(messages = messages, add_generation_prompt = True, bos_token = "<bos>")
    )
    assert hf_prompt.endswith(role_marker + "\n")

    body = _template_body(OLLAMA_TEMPLATES[name])
    assert role_marker + "\n{{ end }}" in body
    ollama_suffix = body[body.rindex("}}") + 2 :]
    assert role_marker + "\n" + ollama_suffix == hf_prompt[-len(role_marker) - 1 :]


def test_qwen3_instruct_system_prompt_has_no_leading_newline():
    body = _template_body(OLLAMA_TEMPLATES["qwen3-instruct"])
    assert "<|im_start|>system\n{{ if .System }}{{ .System }}\n{{- end }}" in body
    assert "{{- if .Tools }}{{ if .System }}\n\n{{ end }}# Tools" in body


@pytest.mark.parametrize("name", ["gemma-3", "gemma3", "gemma-3n", "gemma3n"])
def test_gemma3_system_prompt_goes_into_the_first_user_turn(name):
    body = _template_body(OLLAMA_TEMPLATES[name])
    user_turn = _template_body(OLLAMA_TEMPLATES["gemma3-270m"]).split("{{ if $last }}")[0]
    assert body.startswith(user_turn)
    assert body.count("{{ $.System }}") == 1
    assert '"system"' not in body
    assert body.endswith(
        '{{- end }}\n{{- if and (ne .Role "assistant") $last }}<start_of_turn>model\n{{ end }}\n{{- end }}'
    )

    hf_template = "gemma3n_template" if name.endswith("n") else "gemma3_template"
    messages = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "Hi"}]
    prompt = jinja2.Template(_hf_template(hf_template)).render(
        messages = messages, add_generation_prompt = True, bos_token = ""
    )
    assert prompt == "<start_of_turn>user\nSYS\n\nHi<end_of_turn>\n<start_of_turn>model\n"
