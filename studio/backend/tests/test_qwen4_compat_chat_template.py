# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Qwen4-35B-A3B keeps its Jinja chat template in tokenizer-compat/ (the root tokenizer is remote code). The tokenizer
Studio loads to encode labels must carry it, or the rows are rendered as ChatML while completion masking reads the
processor's Qwen4 markers and masks every label."""

import ast
import os
from pathlib import Path

import pytest

transformers = pytest.importorskip("transformers")

TRAINER = Path(__file__).resolve().parents[1] / "core" / "training" / "trainer.py"
TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
)


def _helper():
    source = TRAINER.read_text(encoding = "utf-8")
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef) and node.name == "_with_compat_chat_template":
            ns = {"os": os}
            exec(ast.get_source_segment(source, node), ns)
            return ns["_with_compat_chat_template"]
    pytest.fail("_with_compat_chat_template not found in core/training/trainer.py")


class _Tok:
    chat_template = None


def _repo(tmp_path, compat = True):
    if compat:
        (tmp_path / "tokenizer-compat").mkdir()
        (tmp_path / "tokenizer-compat" / "chat_template.jinja").write_text(
            TEMPLATE, encoding = "utf-8"
        )
    return str(tmp_path)


def test_missing_template_is_read_from_tokenizer_compat(tmp_path):
    tok = _helper()(_Tok(), _repo(tmp_path), None)
    assert tok.chat_template == TEMPLATE


def test_own_template_and_remote_code_are_left_alone(tmp_path):
    repo = _repo(tmp_path)
    own = _Tok()
    own.chat_template = "own"
    assert _helper()(own, repo, None).chat_template == "own"
    assert _helper()(_Tok(), repo, None, trust_remote_code = True).chat_template is None


def test_repo_without_compat_folder_keeps_none(tmp_path):
    assert _helper()(_Tok(), _repo(tmp_path, compat = False), None).chat_template is None


def test_label_tokenizer_load_goes_through_it():
    source = TRAINER.read_text(encoding = "utf-8")
    start = source.index("def _load_adapter_aware_tokenizer(")
    body = source[start : source.index("\nclass ", start)]
    # Both the direct load and the adapter-without-tokenizer fallback to its base.
    assert body.count("_with_compat_chat_template(") == 2
