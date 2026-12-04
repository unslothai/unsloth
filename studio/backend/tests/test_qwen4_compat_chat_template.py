# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Qwen4's Jinja template lives in tokenizer-compat/; without it, labels render as ChatML and get fully masked."""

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
    assert body.count("_with_compat_chat_template(") == 2


def _loader():
    source = TRAINER.read_text(encoding = "utf-8")
    ns = {"os": os}
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef) and node.name in (
            "_with_compat_chat_template",
            "_load_adapter_aware_tokenizer",
        ):
            exec(ast.get_source_segment(source, node), ns)
    return ns["_load_adapter_aware_tokenizer"]


def test_root_without_a_loadable_tokenizer_takes_tokenizer_compat(tmp_path):
    """A Hub id of Qwen4-35B-A3B: the root tokenizer is remote code transformers cannot build, tokenizer-compat/ has
    a conventional one."""
    import json

    from packaging.version import Version
    from tokenizers import Tokenizer, models, pre_tokenizers

    if Version(transformers.__version__).major < 5:
        pytest.skip(
            "Qwen4 needs transformers 5.26; 4.x reads the root's remote-code config for a local subfolder"
        )

    repo = Path(_repo(tmp_path))
    (repo / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "Qwen4Tokenizer",
                "auto_map": {"AutoTokenizer": ["tokenization_qwen4.Qwen4Tokenizer", None]},
            }
        ),
        encoding = "utf-8",
    )
    tok = Tokenizer(models.WordLevel({"<|im_start|>": 0, "<|im_end|>": 1, "hi": 2}, unk_token = "hi"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.save(str(repo / "tokenizer-compat" / "tokenizer.json"))
    (repo / "tokenizer-compat" / "tokenizer_config.json").write_text(
        json.dumps({"eos_token": "<|im_end|>"}), encoding = "utf-8"
    )
    with pytest.raises(Exception):
        transformers.AutoTokenizer.from_pretrained(str(repo))
    loaded = _loader()(str(repo), None, trust_remote_code = False)
    assert loaded.convert_tokens_to_ids("hi") == 2
    assert loaded.chat_template == TEMPLATE
