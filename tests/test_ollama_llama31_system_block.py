# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Llama 3.1/3.2/3.3 Ollama template: no system header means no <|eot_id|> before the first turn."""

import os
import re
import runpy

import pytest

MAPPERS_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "unsloth",
    "ollama_template_mappers.py",
)
OLLAMA_TEMPLATES = runpy.run_path(MAPPERS_PATH)["OLLAMA_TEMPLATES"]

SYSTEM_IF = "{{- if or .System .Tools }}"
ACTION = re.compile(r"\{\{-?\s*(if|range|with|else|end)\b[^}]*\}\}")


def _system_block(template):
    """Text Go's text/template only emits when .System or .Tools is set."""
    start = template.index(SYSTEM_IF) + len(SYSTEM_IF)
    depth = 1
    for m in ACTION.finditer(template, start):
        if m.group(1) in ("if", "range", "with"):
            depth += 1
        elif m.group(1) == "end":
            depth -= 1
            if depth == 0:
                return template[start : m.start()], template[m.end() :]
    raise AssertionError("unterminated system block")


@pytest.mark.parametrize(
    "name", ["llama-3.1", "llama-31", "llama-3.2", "llama-3.3", "llama-32", "llama-33"]
)
def test_eot_closes_the_system_header_inside_its_block(name):
    inside, after = _system_block(OLLAMA_TEMPLATES[name])
    assert inside.startswith("<|start_header_id|>system<|end_header_id|>")
    assert inside.rstrip().endswith("<|eot_id|>")
    # Outside the block the first thing emitted must be a message header, not a lone <|eot_id|>.
    assert not after.lstrip().startswith("<|eot_id|>")


def _assistant_branch(template):
    start = template.index('{{- else if eq .Role "assistant" }}')
    end = template.index('{{- else if eq .Role "tool" }}', start)
    return template[start:end]


@pytest.mark.parametrize(
    "name", ["llama-3.1", "llama-31", "llama-3.2", "llama-3.3", "llama-32", "llama-33"]
)
def test_tool_call_turn_is_closed_with_eot(name):
    # Official ollama.com/library/llama3.1 template and Meta's chat template: an
    # assistant tool call turn is "\n\n{json}<|eot_id|>" before the ipython result.
    branch = _assistant_branch(OLLAMA_TEMPLATES[name])
    assert branch.rstrip("\n").endswith("{{- end }}{{ if not $last }}<|eot_id|>{{ end }}")
    assert "{{- if .ToolCalls }}\n\n{{ range .ToolCalls }}" in branch
