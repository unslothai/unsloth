# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Granite 3.2 Ollama template keeps the newlines of ollama.com/library/granite3.2 (blob 3e7ca51acd6e)."""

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
    # The template is a Go template: "\n" must reach Ollama as a backslash escape inside the
    # Go string, not be dropped, or the prompt reads "April 2024.You are Granite".
    assert '"Knowledge Cutoff Date: April 2024.\\nYou are Granite, developed by IBM."' in body
    assert "April 2024.You are Granite" not in body


def test_granite32_documents_are_separated():
    body = _template_body(OLLAMA_TEMPLATES["granite-32"])
    # Without these, documents render as "Document doc1Paris is in France. Document doc2...".
    assert '"Document " $identifier "\\n" .Content' in body
    assert '{{- $documents = print $documents "\\n\\n"}}' in body


def test_granite32_has_no_real_newline_inside_go_strings():
    body = _template_body(OLLAMA_TEMPLATES["granite-32"])
    for literal in re.findall(r'print \$\w+ "((?:[^"\\]|\\.)*)"', body):
        assert "\n" not in literal


def test_granite32_generation_prompt_ends_at_role_marker():
    body = _template_body(OLLAMA_TEMPLATES["granite-32"])
    # Like the official template, nothing follows the last {{- end }}, so the prompt ends at
    # "<|start_of_role|>assistant<|end_of_role|>" (the HF chat template adds no newline either).
    assert body.endswith("{{- end }}")
