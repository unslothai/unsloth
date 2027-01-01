# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""JSON/JSONL/CSV records are separate documents: no chunk spans two records and each ends at EOS."""

import json
import sys
import types
from pathlib import Path

import pytest

RAW_TEXT_PATH = Path(__file__).parents[1] / "unsloth" / "dataprep" / "raw_text.py"
EOS, EOS_ID = "</s>", 2


def _load_raw_text():
    module = types.ModuleType("unsloth_raw_text_under_test")
    # create_causal_dataset only needs Dataset.from_dict; keep its input as is.
    datasets = types.SimpleNamespace(Dataset = types.SimpleNamespace(from_dict = lambda data: data))
    real = sys.modules.get("datasets")
    sys.modules["datasets"] = datasets
    try:
        exec(
            compile(RAW_TEXT_PATH.read_text(encoding = "utf-8"), str(RAW_TEXT_PATH), "exec"),
            module.__dict__,
        )
    finally:
        if real is None:
            del sys.modules["datasets"]
        else:
            sys.modules["datasets"] = real
    return module


class WordTokenizer:
    """One token per whitespace-separated word; ids are stable across calls."""

    eos_token, eos_token_id = EOS, EOS_ID

    def __init__(self):
        self.ids = {}
        self.words = {}

    def __call__(
        self,
        text,
        return_tensors = None,
        add_special_tokens = False,
    ):
        ids = [self.ids.setdefault(word, len(self.ids) + 10) for word in text.split()]
        self.words.update({i: w for w, i in self.ids.items()})
        return {"input_ids": [ids]}

    def decode(self, ids, **kwargs):
        return " ".join(self.words[int(i)] for i in ids)


RECORDS = ["alpha beta gamma", "delta epsilon zeta", "eta theta iota"]


def _write(tmp_path, suffix):
    path = tmp_path / f"corpus{suffix}"
    if suffix == ".jsonl":
        path.write_text("".join(json.dumps({"text": r}) + "\n" for r in RECORDS), encoding = "utf-8")
    elif suffix == ".json":
        path.write_text(json.dumps([{"text": r} for r in RECORDS]), encoding = "utf-8")
    else:
        path.write_text("text\n" + "".join(f"{r}\n" for r in RECORDS), encoding = "utf-8")
    return path


def _record_of(tokenizer):
    return {tokenizer.ids[w]: n for n, r in enumerate(RECORDS) for w in r.split()}


@pytest.mark.parametrize("suffix", [".jsonl", ".json", ".csv"])
def test_tokenized_chunks_stay_inside_one_record(tmp_path, suffix):
    tokenizer = WordTokenizer()
    loader = _load_raw_text().RawTextDataLoader(tokenizer, chunk_size = 5, stride = 1)
    rows = loader.load_from_file(str(_write(tmp_path, suffix)))["input_ids"]
    record_of = _record_of(tokenizer)
    for row in rows:
        assert len({record_of[t] for t in row if t != EOS_ID}) == 1, rows
    assert sum(row.count(EOS_ID) for row in rows) == len(RECORDS), rows
    assert all(row[-1] == EOS_ID for row in rows), rows


@pytest.mark.parametrize("suffix", [".jsonl", ".json", ".csv"])
def test_text_chunks_are_one_record_each(tmp_path, suffix):
    loader = _load_raw_text().RawTextDataLoader(
        WordTokenizer(), chunk_size = 5, stride = 1, return_tokenized = False
    )
    texts = loader.load_from_file(str(_write(tmp_path, suffix)))["text"]
    assert texts == [r + EOS for r in RECORDS]


def test_long_record_still_strides_and_ends_with_one_eos(tmp_path):
    long_record = " ".join(f"w{i}" for i in range(12))
    path = tmp_path / "corpus.jsonl"
    path.write_text(
        json.dumps({"text": long_record}) + "\n" + json.dumps({"text": "short one"}) + "\n",
        encoding = "utf-8",
    )
    loader = _load_raw_text().RawTextDataLoader(
        WordTokenizer(), chunk_size = 5, stride = 1, return_tokenized = False
    )
    texts = loader.load_from_file(str(path))["text"]
    assert texts[-1] == "short one" + EOS
    long_chunks = texts[:-1]
    assert len(long_chunks) > 1
    assert [t.endswith(EOS) for t in long_chunks] == [False] * (len(long_chunks) - 1) + [True]


def test_load_from_files_matches_load_from_file(tmp_path):
    loader = _load_raw_text().RawTextDataLoader(
        WordTokenizer(), chunk_size = 5, stride = 1, return_tokenized = False
    )
    path = str(_write(tmp_path, ".jsonl"))
    assert loader.load_from_files([path])["text"] == loader.load_from_file(path)["text"]


def test_join_records_keeps_the_old_joined_stream(tmp_path):
    loader = _load_raw_text().RawTextDataLoader(
        WordTokenizer(), chunk_size = 5, stride = 1, return_tokenized = False, join_records = True
    )
    texts = loader.load_from_file(str(_write(tmp_path, ".jsonl")))["text"]
    assert texts == ["alpha beta gamma delta epsilon", "epsilon zeta eta theta iota", "iota" + EOS]


def test_plain_text_is_still_one_document(tmp_path):
    path = tmp_path / "corpus.txt"
    path.write_text("one two\n\nthree four", encoding = "utf-8")
    loader = _load_raw_text().RawTextDataLoader(
        WordTokenizer(), chunk_size = 8, stride = 1, return_tokenized = False
    )
    assert loader.load_from_file(str(path))["text"] == ["one two\n\nthree four" + EOS]


def test_file_with_only_empty_records_raises(tmp_path):
    path = tmp_path / "corpus.jsonl"
    path.write_text('{"text": "   "}\n{"other": "x"}\n', encoding = "utf-8")
    loader = _load_raw_text().RawTextDataLoader(WordTokenizer(), chunk_size = 5, stride = 1)
    with pytest.raises(ValueError, match = "empty"):
        loader.load_from_file(str(path))


@pytest.mark.parametrize("suffix", [".json", ".jsonl", ".csv"])
def test_blank_fields_fall_through_without_trimming_text(tmp_path, suffix):
    path = tmp_path / f"corpus{suffix}"
    if suffix == ".csv":
        data = 'text,content,body\n \t,\u00a0,"  first\n"\n  second ,ignored\n \n'
    else:
        records = [
            {"text": " \t", "content": "\u00a0", "message": None, "body": "  first\n"},
            {"text": "  second ", "content": "ignored"},
            {"text": " "},
        ]
        data = json.dumps(records) if suffix == ".json" else "\n".join(map(json.dumps, records))
    path.write_text(data, encoding = "utf-8")
    loader = _load_raw_text().RawTextDataLoader(WordTokenizer(), return_tokenized = False)
    assert loader.load_from_file(str(path))["text"] == ["  first\n" + EOS, "  second " + EOS]


def test_join_records_preserves_first_blank_when_no_text_is_available(tmp_path):
    path = tmp_path / "corpus.csv"
    path.write_text("text,content\nstart,\n \t,  \nend,\n", encoding = "utf-8")
    loader = _load_raw_text().RawTextDataLoader(
        WordTokenizer(), return_tokenized = False, join_records = True
    )
    assert loader.load_from_file(str(path))["text"] == ["start\n\n \t\n\nend" + EOS]
