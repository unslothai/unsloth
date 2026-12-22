# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""A tokenizer's Python vocabulary must not make every dataset map slow.

transformers 5 keeps `_vocab` and `_merges` on the tokenizer. datasets walked them entry by entry in Python for each
fingerprint and for each num_proc worker: 4 to 5 s each time for Gemma. The work must not grow with the vocabulary.
"""

import copy
import pickle

import pytest

import unsloth  # noqa: F401
import datasets.utils._dill as datasets_dill
import dill

pytest.importorskip(
    "transformers.tokenization_utils_tokenizers", reason = "transformers 4 keeps no Python vocabulary"
)
from transformers import GemmaTokenizer, Qwen2Tokenizer  # noqa: E402

SIZE = 5000


def _tokenizer(cls = GemmaTokenizer, last = "zz"):
    letters = [chr(ord("a") + i) for i in range(26)]
    vocab = {
        token: i
        for i, token in enumerate(
            ["<pad>", "<eos>", "<bos>", "<unk>", "<mask>", "<|endoftext|>", *letters]
        )
    }
    merges = [(a, b) for a in letters for b in letters if a + b != "zz"] + [(last[0], last[1:])]
    for a, b in merges:
        vocab.setdefault(a + b, len(vocab))
    while len(vocab) < SIZE:
        vocab[f"token {len(vocab)} \u00e9 \U0001f600"] = len(vocab)
    return cls(vocab = vocab, merges = merges)


@pytest.fixture
def saves(monkeypatch):
    count = [0]
    real = pickle._Pickler.save

    def save(self, *args, **kwargs):
        count[0] += 1
        return real(self, *args, **kwargs)

    monkeypatch.setattr(pickle._Pickler, "save", save)
    return count


@pytest.mark.parametrize("cls", [GemmaTokenizer, Qwen2Tokenizer])
@pytest.mark.parametrize("dumps", [datasets_dill.dumps, dill.dumps], ids = ["fingerprint", "worker"])
def test_the_work_does_not_grow_with_the_vocabulary(saves, cls, dumps):
    tokenizer = _tokenizer(cls)
    saves[0] = 0
    dumps(tokenizer)
    assert 0 < saves[0] < SIZE / 2


def test_the_fingerprint_follows_the_content():
    first = datasets_dill.dumps(_tokenizer())
    assert datasets_dill.dumps(_tokenizer()) == first
    assert datasets_dill.dumps(_tokenizer(last = "zq")) != first


def test_the_fingerprint_ignores_the_order_of_the_vocabulary():
    # A vocabulary taken from another tokenizer's get_vocab() has a new order in every process.
    vocab = {token: i for i, token in enumerate("abcdef")}
    other = dict(reversed(vocab.items()))
    first = datasets_dill.dumps(Qwen2Tokenizer(vocab = vocab, merges = []))
    assert datasets_dill.dumps(Qwen2Tokenizer(vocab = other, merges = [])) == first


def test_a_worker_gets_the_same_tokenizer_without_unsloth():
    tokenizer = _tokenizer()
    data = dill.dumps(tokenizer)
    assert b"unsloth" not in data
    other = pickle.loads(data)
    assert type(other._vocab) is dict and type(other._merges) is list
    assert other._vocab == tokenizer._vocab and other._merges == tokenizer._merges
    assert other("abba zz").input_ids == tokenizer("abba zz").input_ids


def test_a_deep_copy_is_independent_and_stays_fast(saves):
    tokenizer = _tokenizer()
    other = copy.deepcopy(tokenizer)
    assert other._vocab == tokenizer._vocab and other._merges == tokenizer._merges
    other._vocab["new"] = 1
    other._merges.append(("n", "ew"))
    assert "new" not in tokenizer._vocab and ("n", "ew") not in tokenizer._merges
    saves[0] = 0
    dill.dumps(other)
    assert saves[0] < SIZE / 2


def test_an_entry_marshal_cannot_write_still_pickles():
    tokenizer = _tokenizer()
    marker = object  # a class: pickle can write it, marshal cannot
    tokenizer._vocab["odd"] = marker
    tokenizer._merges.append(marker)
    other = pickle.loads(pickle.dumps(tokenizer))
    assert other._vocab["odd"] is marker and other._merges[-1] is marker
    assert type(other._vocab) is dict and type(other._merges) is list


def test_a_saved_tokenizer_loads_the_same(tmp_path):
    tokenizer = _tokenizer()
    tokenizer.save_pretrained(tmp_path)
    other = GemmaTokenizer.from_pretrained(tmp_path)
    assert other._vocab == tokenizer._vocab
    assert other("abba zz").input_ids == tokenizer("abba zz").input_ids
