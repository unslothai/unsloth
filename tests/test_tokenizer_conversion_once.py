# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import base64
import os
import subprocess
import sys
import threading
import types

import pytest
from tokenizers import Tokenizer
from transformers import PreTrainedTokenizerFast

import unsloth  # noqa: F401
import unsloth._tokenizer_conversion as conversion

converters = sys.modules["transformers.convert_slow_tokenizer"]
TEXT = "the then hello <|end|> \u00e9\u4f60 hhee\n  the<|end|>"


def _write_ranks(path, extra = ()):
    ranks = [bytes([i]) for i in range(256)]
    ranks += [b"th", b"he", b"the", b"ll", b"hell", b"hello", *extra]
    lines = [base64.b64encode(token) + b" %d" % rank for rank, token in enumerate(ranks)]
    path.write_bytes(b"\n".join(lines))


def _load_ranks(path):
    with open(path, "rb") as file:
        rows = [line.split() for line in file.read().splitlines() if line]
    return {base64.b64decode(token): int(rank) for token, rank in rows}


@pytest.fixture
def repo(tmp_path, monkeypatch):
    fake = types.ModuleType("tiktoken")
    fake.load = types.ModuleType("tiktoken.load")
    fake.load.load_tiktoken_bpe = _load_ranks
    monkeypatch.setitem(sys.modules, "tiktoken", fake)
    monkeypatch.setitem(sys.modules, "tiktoken.load", fake.load)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.delenv("UNSLOTH_TOKENIZER_CACHE", raising = False)
    monkeypatch.setattr(conversion, "_unsaved", {})
    folder = tmp_path / "model"
    folder.mkdir()
    _write_ranks(folder / "tiktoken.model")
    return folder


@pytest.fixture
def runs(monkeypatch):
    threads = []
    real = converters.TikTokenConverter.extract_vocab_merges_from_model

    def extract(self, *args, **kwargs):
        threads.append(threading.current_thread())
        return real(self, *args, **kwargs)

    monkeypatch.setattr(converters.TikTokenConverter, "extract_vocab_merges_from_model", extract)
    return threads


def _load(repo, special = ("<|end|>",)):
    return PreTrainedTokenizerFast.from_pretrained(
        str(repo),
        vocab_file = str(repo / "tiktoken.model"),
        additional_special_tokens = list(special),
    )


def _files(tmp_path):
    folder = tmp_path / "cache" / "unsloth" / "tokenizers"
    return sorted(os.listdir(folder)) if folder.is_dir() else []


def _same(one, other):
    assert one.backend_tokenizer.to_str() == other.backend_tokenizer.to_str()
    ids = one(TEXT).input_ids
    assert ids and ids == other(TEXT).input_ids
    assert one.decode(ids) == other.decode(ids)


def test_one_conversion_gives_what_transformers_gives(repo, runs, monkeypatch, tmp_path):
    monkeypatch.setenv("UNSLOTH_TOKENIZER_CACHE", "0")
    before = _load(repo)
    assert runs == [threading.current_thread()] and _files(tmp_path) == []
    monkeypatch.setenv("UNSLOTH_TOKENIZER_CACHE", "1")
    first, second = _load(repo), _load(repo)
    assert len(runs) == 2 and len(_files(tmp_path)) == 1
    _same(first, before)
    _same(second, before)
    assert os.listdir(repo) == ["tiktoken.model"]


def test_the_switch_converts_every_time(repo, runs, monkeypatch, tmp_path):
    monkeypatch.setenv("UNSLOTH_TOKENIZER_CACHE", "0")
    _load(repo), _load(repo)
    assert len(runs) == 2 and _files(tmp_path) == []


def test_each_load_has_its_own_tokenizer(repo):
    first, second = _load(repo), _load(repo)
    first.add_tokens(["<new>"])
    assert "<new>" in first.get_vocab()
    assert "<new>" not in second.get_vocab() and "<new>" not in _load(repo).get_vocab()


def test_it_runs_on_its_own_stack(repo, runs):
    _load(repo)
    assert len(runs) == 1 and runs[0] is not threading.current_thread()


def test_other_content_or_tokens_convert_again(repo, runs, tmp_path):
    _load(repo)
    _write_ranks(repo / "tiktoken.model", extra = [b"hh"])
    assert "hh" in _load(repo).get_vocab() and len(runs) == 2
    assert "<|two|>" in _load(repo, ["<|end|>", "<|two|>"]).get_vocab() and len(runs) == 3
    converter = converters.TikTokenConverter(str(repo / "tiktoken.model"), pattern = ".")
    keys = {conversion._key(converter)}
    converter.pattern = "a"
    keys.add(conversion._key(converter))
    converter.add_prefix_space = True
    keys.add(conversion._key(converter))
    assert None not in keys and len(keys) == 3


def test_a_folder_that_cannot_be_written_keeps_it_for_the_process(
    repo, runs, monkeypatch, tmp_path
):
    (tmp_path / "file").write_text("")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "file"))
    first, second = _load(repo), _load(repo)
    assert len(runs) == 1
    _same(first, second)


def test_a_broken_stored_file_is_converted_again(repo, runs, tmp_path):
    first = _load(repo)
    path = tmp_path / "cache" / "unsloth" / "tokenizers" / _files(tmp_path)[0]
    path.write_text('{"model":')
    _same(first, _load(repo))
    _load(repo)
    assert len(runs) == 2


def test_only_the_newest_files_stay(repo, tmp_path, monkeypatch):
    monkeypatch.setattr(conversion, "_KEEP", 2)
    for name in ("a", "b", "c"):
        _load(repo, [f"<|{name}|>"])
    assert len(_files(tmp_path)) == 2


def test_an_error_reaches_the_caller(repo, monkeypatch):
    def broken(self, *args, **kwargs):
        raise KeyError("broken")

    monkeypatch.setattr(converters.TikTokenConverter, "extract_vocab_merges_from_model", broken)
    with pytest.raises(KeyError, match = "broken"):
        converters.TikTokenConverter(str(repo / "tiktoken.model")).converted()


def test_a_subclass_is_not_stored(repo, tmp_path):
    class Other(converters.TikTokenConverter):
        pass

    Other(str(repo / "tiktoken.model"), additional_special_tokens = []).converted()
    assert _files(tmp_path) == []


def test_the_tokenizer_of_the_caller_is_still_copied(repo):
    mine = _load(repo).backend_tokenizer
    tokenizer = PreTrainedTokenizerFast(tokenizer_object = mine)
    tokenizer.add_tokens(["<new>"])
    assert mine.token_to_id("<new>") is None and isinstance(mine, Tokenizer)


def test_a_loaded_tokenizer_is_not_copied(repo, monkeypatch):
    pytest.importorskip("transformers.tokenization_utils_tokenizers")
    handed = []
    monkeypatch.setattr(
        conversion._Unshared,
        "__deepcopy__",
        lambda self, memo: handed.append(self.tokenizer) or self.tokenizer,
    )
    first, second = _load(repo), _load(repo)
    assert [first._tokenizer is handed[0], second._tokenizer is handed[1]] == [True, True]


def test_import_unsloth_alone_installs_every_patch():
    script = """
import sys, unsloth
from unsloth._tokenizer_conversion import _FLAG
found = []
for module, owner, name in (
    ("convert_slow_tokenizer", "TikTokenConverter", "converted"),
    ("convert_slow_tokenizer", "MistralConverter", "converted"),
    ("convert_slow_tokenizer", "SentencePieceExtractor", "extract"),
    ("convert_slow_tokenizer", "GemmaSentencePieceExtractor", "extract"),
    ("tokenization_utils_tokenizers", "TokenizersBackend", "convert_to_native_format"),
):
    function = getattr(getattr(sys.modules.get("transformers." + module), owner, None), name, None)
    if function is not None:
        found.append(owner)
        assert getattr(function, _FLAG, False), owner
assert "TikTokenConverter" in found
"""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.pathsep.join([root, *filter(None, [os.environ.get("PYTHONPATH")])])
    run = subprocess.run(
        [sys.executable, "-c", script],
        env = {
            **os.environ,
            "PYTHONPATH": path,
            "UNSLOTH_FORCE_CPU": "1",
            "CUDA_VISIBLE_DEVICES": "",
        },
        capture_output = True,
        text = True,
        encoding = "utf-8",
        errors = "replace",
    )
    assert run.returncode == 0, run.stderr[-3000:]
