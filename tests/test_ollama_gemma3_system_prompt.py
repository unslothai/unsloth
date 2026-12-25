# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Gemma 3 has no system role: its chat template puts the system prompt inside the first user turn."""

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

# "{{-" trims the text before it, so this renders "<start_of_turn>user\n{system}\n\n{user}<end_of_turn>\n".
USER_TURN = """{{- if eq .Role "user" }}<start_of_turn>user
{{- if (and (not $systemPromptAdded) $.System) }}
{{- $systemPromptAdded = true }}
{{ $.System }}
{{ end }}
{{ .Content }}<end_of_turn>
"""

# After the role branches, so the reply also starts when a system message comes last.
# gemma3-270m keeps the ending of Ollama's own template (see test_ollama_template_trailing_newline.py).
REPLY_START = """
{{- end }}
{{- if and (ne .Role "assistant") $last }}<start_of_turn>model
{{ end }}
{{- end }}"""


@pytest.mark.parametrize("name", ["gemma-3", "gemma3", "gemma3-270m", "gemma-3n", "gemma3n"])
def test_system_prompt_goes_into_the_first_user_turn(name):
    body = re.search(r'TEMPLATE """(.*?)"""', OLLAMA_TEMPLATES[name], re.S).group(1)
    assert body.startswith("{{- $systemPromptAdded := false }}\n{{- range $i, $_ := .Messages }}")
    assert USER_TURN in body
    if name != "gemma3-270m":
        assert body.endswith(REPLY_START)
    assert '"system"' not in body


@pytest.mark.parametrize("name", ["gemma3_template", "gemma3n_template"])
def test_fine_tuning_template_uses_one_turn(name):
    with open(os.path.join(UNSLOTH_DIR, "chat_templates.py"), encoding = "utf-8") as f:
        tree = ast.parse(f.read())
    values = {
        target.id: node.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name)
    }
    value = values[name]
    template = ast.literal_eval(values[value.id] if isinstance(value, ast.Name) else value)
    messages = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "Hi"}]
    prompt = (
        jinja2.Environment()
        .from_string(template)
        .render(
            messages = messages,
            add_generation_prompt = True,
            bos_token = "",
        )
    )
    assert prompt == "<start_of_turn>user\nSYS\n\nHi<end_of_turn>\n<start_of_turn>model\n"
