# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Newlines follow https://ollama.com/library/granite3.2 (blob 3e7ca51acd6e)."""

import os
import re
import runpy

MAPPERS_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "unsloth",
    "ollama_template_mappers.py",
)
OLLAMA_TEMPLATES = runpy.run_path(MAPPERS_PATH)["OLLAMA_TEMPLATES"]


def _template_body(modelfile):
    return re.search(r'TEMPLATE """(.*?)"""', modelfile, re.S).group(1)


def test_granite32_default_system_prompt_has_newline():
    body = _template_body(OLLAMA_TEMPLATES["granite-32"])
    assert '"Knowledge Cutoff Date: April 2024.\\nYou are Granite, developed by IBM."' in body
    assert "April 2024.You are Granite" not in body


def test_granite32_documents_are_separated():
    body = _template_body(OLLAMA_TEMPLATES["granite-32"])
    assert '"Document " $identifier "\\n" .Content' in body
    assert '{{- $documents = print $documents "\\n\\n"}}' in body


def test_granite32_has_no_real_newline_inside_go_strings():
    body = _template_body(OLLAMA_TEMPLATES["granite-32"])
    for literal in re.findall(r'print \$\w+ "((?:[^"\\]|\\.)*)"', body):
        assert "\n" not in literal


def test_granite32_generation_prompt_ends_at_role_marker():
    body = _template_body(OLLAMA_TEMPLATES["granite-32"])
    assert body.endswith("{{- end }}")
