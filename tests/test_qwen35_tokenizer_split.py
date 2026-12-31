# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Qwen3.5+ repos that ship Qwen2's split in tokenizer.json load with Qwen3.5's (#21115)."""

import ast
import json
from pathlib import Path

import pytest

pytest.importorskip("tokenizers")
pytest.importorskip("transformers")
fixes = pytest.importorskip("unsloth.import_fixes", exc_type = ImportError)
tu = pytest.importorskip("unsloth.tokenizer_utils", exc_type = ImportError)

from tokenizers import (  # noqa: E402
    Regex,
    Tokenizer,
    decoders,
    models,
    normalizers,
    pre_tokenizers,
    trainers,
)
from transformers import AutoTokenizer  # noqa: E402
from transformers.tokenization_utils_base import PreTrainedTokenizerBase  # noqa: E402

HINDI = "नमस्ते दुनिया, हिंदी में लिखिए"
TEXTS = [HINDI, "ภาษาไทย ที่นี่", "def f(x): return x**2  # ok\n"]


def _tokenizer(split):
    tok = Tokenizer(models.BPE())
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(split), "isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space = False, use_regex = False),
        ]
    )
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size = 600,
        special_tokens = [],
        initial_alphabet = sorted(pre_tokenizers.ByteLevel.alphabet()),
    )
    tok.train_from_iterator(TEXTS * 30, trainer = trainer)
    return tok


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A repo with Qwen2's split, and the ids that Qwen3.5's gives for the same vocabulary."""
    wanted = _tokenizer(fixes._QWEN35_SPLIT)
    state = json.loads(wanted.to_str())
    state["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] = fixes._QWEN2_SPLIT
    (tmp_path / "tokenizer.json").write_text(json.dumps(state))
    config = {"tokenizer_class": "Qwen2Tokenizer", "eos_token": None, "pad_token": None}
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(config))
    monkeypatch.setattr(fixes, "_QWEN35_VOCAB_SIZE", wanted.get_vocab_size(with_added_tokens = False))
    fixes.fix_transformers_tokenizer_config_vocab_file_override()
    tu._reference_probe.cache_clear()
    yield str(tmp_path), {text: wanted.encode(text).ids for text in TEXTS}
    tu._reference_probe.cache_clear()


def _ids(tokenizer):
    return {text: tokenizer(text, add_special_tokens = False).input_ids for text in TEXTS}


def test_the_file_alone_cuts_off_combining_marks(repo):
    path, wanted = repo
    assert Tokenizer.from_file(f"{path}/tokenizer.json").encode(HINDI).ids != wanted[HINDI]


def test_every_way_to_load_uses_the_right_split(repo, tmp_path):
    path, wanted = repo
    loaded = AutoTokenizer.from_pretrained(path)
    assert _ids(loaded) == wanted
    # The repair against tokenizer.json must not bring the file's split back.
    assert _ids(tu._repair_tokenizer_backend_from_json(loaded)) == wanted
    assert _ids(tu.load_correct_tokenizer(path)) == wanted

    loaded.save_pretrained(str(tmp_path / "saved"))
    saved = Tokenizer.from_file(str(tmp_path / "saved" / "tokenizer.json"))
    assert {text: saved.encode(text, add_special_tokens = False).ids for text in TEXTS} == wanted


def test_other_vocabularies_keep_qwen2s_split(repo, monkeypatch):
    path, _ = repo
    monkeypatch.setattr(fixes, "_QWEN35_VOCAB_SIZE", 248044)
    backend = Tokenizer.from_file(f"{path}/tokenizer.json")
    before = backend.pre_tokenizer.__getstate__()
    assert not fixes._use_qwen35_split(backend)
    assert backend.pre_tokenizer.__getstate__() == before
    assert not fixes._use_qwen35_split(Tokenizer(models.BPE()))


def test_a_corrected_tokenizer_is_left_alone(repo):
    backend = Tokenizer.from_file(f"{repo[0]}/tokenizer.json")
    assert fixes._use_qwen35_split(backend)
    assert not fixes._use_qwen35_split(backend)


def test_only_the_regex_changes(repo):
    state = json.loads(Path(repo[0], "tokenizer.json").read_text(encoding = "utf-8"))
    split, byte_level = state["pre_tokenizer"]["pretokenizers"]
    byte_level.update(add_prefix_space = True, trim_offsets = False)
    backend = Tokenizer.from_str(json.dumps(state))
    assert fixes._use_qwen35_split(backend)
    split["pattern"]["Regex"] = fixes._QWEN35_SPLIT
    assert json.loads(backend.to_str()) == state


def test_an_unknown_backend_is_left_alone():
    assert not fixes._use_qwen35_split(object())


def test_the_switch_keeps_the_file(repo, monkeypatch):
    path, _ = repo
    monkeypatch.setenv("UNSLOTH_DISABLE_TOKENIZER_JSON_REPAIR", "1")
    file = Tokenizer.from_file(f"{path}/tokenizer.json")
    assert _ids(AutoTokenizer.from_pretrained(path))[HINDI] == file.encode(HINDI).ids


def test_installing_twice_wraps_once(repo):
    before = PreTrainedTokenizerBase.__dict__["_from_pretrained"].__func__
    fixes.fix_transformers_tokenizer_config_vocab_file_override()
    assert PreTrainedTokenizerBase.__dict__["_from_pretrained"].__func__ is before


def test_the_gguf_loader_uses_the_same_splits():
    # Read from the source: the module imports only on transformers >= 5.18.
    source = Path(fixes.__file__).with_name("models") / "gguf_packed_archs.py"
    splits = {}
    for node in ast.parse(source.read_text(encoding = "utf-8")).body:
        if isinstance(node, ast.Assign) and node.targets[0].id in ("_QWEN2_SPLIT", "_QWEN35_SPLIT"):
            splits[node.targets[0].id] = ast.literal_eval(node.value)
    assert splits == {"_QWEN2_SPLIT": fixes._QWEN2_SPLIT, "_QWEN35_SPLIT": fixes._QWEN35_SPLIT}
