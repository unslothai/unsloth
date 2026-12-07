# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Qwen4's Jinja template lives in tokenizer-compat/; without it, labels render as ChatML and get fully masked."""

import ast
import os
from pathlib import Path

import pytest

transformers = pytest.importorskip("transformers")
# Resolved at collection: under xdist, other files stub or purge transformers modules, and a later lazy
# `from transformers import AutoTokenizer` then fails ("Could not import module 'AutoTokenizer'").
_REAL_AUTO_TOKENIZER = transformers.AutoTokenizer
_REAL_FAST_TOKENIZER = transformers.PreTrainedTokenizerFast


@pytest.fixture(autouse = True)
def _real_transformers(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setattr(transformers, "AutoTokenizer", _REAL_AUTO_TOKENIZER, raising = False)
    monkeypatch.setattr(
        transformers, "PreTrainedTokenizerFast", _REAL_FAST_TOKENIZER, raising = False
    )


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
    start = source.index("def _load_root_or_compat_tokenizer(")
    body = source[start : source.index("\nclass ", start)]
    assert body.count("_with_compat_chat_template(") == 1
    assert body.count("_load_root_or_compat_tokenizer(") == 3


def _loader():
    source = TRAINER.read_text(encoding = "utf-8")
    ns = {"os": os}
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef) and node.name in (
            "_with_compat_chat_template",
            "_tokenizer_import_error",
            "_load_root_or_compat_tokenizer",
            "_load_adapter_aware_tokenizer",
        ):
            exec(ast.get_source_segment(source, node), ns)
    return ns["_load_adapter_aware_tokenizer"]


def test_root_without_a_loadable_tokenizer_takes_tokenizer_compat(tmp_path):
    """A Hub id of Qwen4-35B-A3B: the root tokenizer is remote code transformers cannot build, tokenizer-compat/ has
    a conventional one."""
    _skip_below_5()
    repo = _hub_like_repo(tmp_path)
    with pytest.raises(Exception):
        transformers.AutoTokenizer.from_pretrained(str(repo))
    loaded = _loader()(str(repo), None, trust_remote_code = False)
    assert loaded.convert_tokens_to_ids("hi") == 2
    assert loaded.chat_template == TEMPLATE


def test_adapter_without_tokenizer_takes_its_bases_tokenizer_compat(tmp_path, monkeypatch):
    """A Qwen4 LoRA adapter saved without tokenizer files: its base needs the same tokenizer-compat retry."""
    import sys
    import types

    _skip_below_5()
    base = _hub_like_repo(_mkdir(tmp_path / "base"))
    adapter = _mkdir(tmp_path / "adapter")
    module = types.ModuleType("utils.models.model_config")
    module.get_base_model_from_lora_identifier = lambda name, token: str(base)
    monkeypatch.setitem(sys.modules, "utils.models.model_config", module)
    loaded = _loader()(str(adapter), None, trust_remote_code = False)
    assert loaded.convert_tokens_to_ids("hi") == 2
    assert loaded.chat_template == TEMPLATE


def _mkdir(path):
    path.mkdir()
    return path


def _skip_below_5():
    from packaging.version import Version
    if Version(transformers.__version__).major < 5:
        pytest.skip(
            "Qwen4 needs transformers 5.26; 4.x reads the root's remote-code config for a local subfolder"
        )


def _hub_like_repo(tmp_path):
    import json

    from tokenizers import Tokenizer, models, pre_tokenizers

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
    return repo


def _loader_with_logger(records):
    source = TRAINER.read_text(encoding = "utf-8")

    class _Logger:
        def warning(self, msg, *args):
            records.append(msg % args)

    ns = {"os": os, "logger": _Logger()}
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef) and node.name in (
            "_with_compat_chat_template",
            "_tokenizer_import_error",
            "_load_root_or_compat_tokenizer",
        ):
            exec(ast.get_source_segment(source, node), ns)
    return ns["_load_root_or_compat_tokenizer"]


def _remote_tokenizer(repo, body):
    (repo / "tokenization_qwen4.py").write_text(body, encoding = "utf-8")


def test_remote_code_tokenizer_that_cannot_import_takes_tokenizer_compat(tmp_path):
    _skip_below_5()
    repo = _hub_like_repo(tmp_path)
    _remote_tokenizer(
        repo,
        "class Qwen4Tokenizer:\n    def init_xgrammar(self):\n        import xgrammar_not_installed_here\n",
    )
    records = []
    loaded = _loader_with_logger(records)(str(repo), None, trust_remote_code = True)
    assert loaded.convert_tokens_to_ids("hi") == 2
    assert loaded.chat_template == TEMPLATE
    assert len(records) == 1 and "xgrammar_not_installed_here" in records[0]


def test_remote_code_tokenizer_that_imports_keeps_its_own_error(tmp_path):
    _skip_below_5()
    repo = _hub_like_repo(tmp_path)
    _remote_tokenizer(repo, "import os\n")
    records = []
    with pytest.raises(Exception) as excinfo:
        _loader_with_logger(records)(str(repo), None, trust_remote_code = True)
    assert "packages that were not found" not in str(excinfo.value)
    assert records == []


def test_a_missing_compat_folder_reraises_the_root_error_alone(tmp_path):
    _skip_below_5()
    repo = _hub_like_repo(tmp_path)
    import shutil

    shutil.rmtree(repo / "tokenizer-compat")
    with pytest.raises(Exception) as excinfo:
        _loader_with_logger([])(str(repo), None, trust_remote_code = False)
    assert excinfo.value.__suppress_context__ is True


def test_unsloth_import_check_catches_a_reworded_import_error(tmp_path, monkeypatch):
    import sys
    import types

    _skip_below_5()
    repo = _hub_like_repo(tmp_path)
    _remote_tokenizer(repo, "import os\n")
    vision = types.ModuleType("unsloth.models.vision")
    vision._remote_tokenizer_import_error = lambda name, **kwargs: ImportError(
        "needs xgrammar_reworded"
    )
    for name, module in (
        ("unsloth", types.ModuleType("unsloth")),
        ("unsloth.models", types.ModuleType("unsloth.models")),
        ("unsloth.models.vision", vision),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    records = []
    loaded = _loader_with_logger(records)(str(repo), None, trust_remote_code = True)
    assert loaded.convert_tokens_to_ids("hi") == 2
    assert len(records) == 1 and "xgrammar_reworded" in records[0]
    assert "chat encoding code are not in use" in records[0]
