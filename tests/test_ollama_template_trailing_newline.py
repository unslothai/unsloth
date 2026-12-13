# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Ollama templates end where their ollama.com blobs end, with no extra newline.

Ollama keeps the text between the TEMPLATE triple quotes verbatim, so a newline after the
last {{- end }} is appended to every prompt: Qwen3-2507 would get "<|im_start|>assistant\\n\\n"
and Gemma 3 270M "<start_of_turn>model\\n\\n" instead of the single newline they were trained on.
"""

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
    # Read the literal from chat_templates.py without importing unsloth.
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

    # For a last user message Ollama emits the role marker line inside
    # "{{ if $last }}...{{ end }}", then only the closing {{- end }} actions (which emit
    # nothing) and the text after the last one, which it keeps verbatim. That text must be
    # empty, or the prompt ends with an extra newline the model never saw in training.
    body = _template_body(OLLAMA_TEMPLATES[name])
    assert role_marker + "\n{{ end }}" in body
    ollama_suffix = body[body.rindex("}}") + 2 :]
    assert role_marker + "\n" + ollama_suffix == hf_prompt[-len(role_marker) - 1 :]
