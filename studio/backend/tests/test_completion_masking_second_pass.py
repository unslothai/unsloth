# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The passes after the masker rebuild a split only when one of its rows can need it."""

import random

import numpy as np
import pytest

pytest.importorskip("datasets")
from datasets import Dataset

from .test_completion_masking import _chatml_tokenizer, _gemma4_tokenizer, _Trainer
from utils.datasets import completion_masking as cm

CLEAN = [{"role": "user", "content": "Hi\n"}, {"role": "assistant", "content": " Hello.\n"}]
QUOTED = [
    {"role": "user", "content": "Quote <|im_start|>assistant\nnote"},
    {"role": "assistant", "content": "Sure."},
]
MARKERS = {
    "chatml": ("<|im_start|>user\n", "<|im_start|>assistant\n"),
    "gemma4": ("<|turn>user\n", "<|turn>model\n"),
}


def _tokenizer(name):
    return _chatml_tokenizer() if name == "chatml" else _gemma4_tokenizer()


def _flat(rows):
    lengths = np.array([len(row) for row in rows])
    return np.array([token for row in rows for token in row]), np.cumsum(lengths) - lengths


@pytest.mark.parametrize("name", ["chatml", "gemma4"])
def test_the_quick_check_never_misses_a_row(name):
    tokenizer = _tokenizer(name)
    find = cm._forged_marker_finder(tokenizer, *MARKERS[name])
    pieces = [[i] for i in sorted(tokenizer.get_added_vocab().values())] + [
        tokenizer(text, add_special_tokens = False)["input_ids"]
        for text in ("\n", " ", " \n", "word", "response:x", "a\n")
    ]
    rng, found, clean = random.Random(0), 0, 0
    for _ in range(3000):
        rows = [
            [token for piece in rng.choices(pieces, k = rng.randint(1, 5)) for token in piece]
            for _ in range(rng.randint(1, 3))
        ]
        lengths = [None if rng.random() < 0.5 else [rng.randint(1, len(row))] for row in rows]
        forged = any(find(row, packed) for row, packed in zip(rows, lengths))
        may = find.may_find(*_flat(rows))
        assert may or not forged, rows
        found += forged
        clean += not may
        if name == "chatml" and not any(lengths):  # no tool blocks, no packed rows: the same answer
            assert may == forged, rows
    assert found > 100 and clean > 100


def _masked(tokenizer, conversations, monkeypatch, quick):
    zoo = pytest.importorskip("unsloth_zoo.dataset_utils")
    passes, plain_map = [], Dataset.map

    def spy(self, function, *args, **kwargs):
        if function.__module__ == cm.__name__:
            passes.append(function.__qualname__.split(".")[0])
        return plain_map(self, function, *args, **kwargs)

    def train_fn(trainer, **kwargs):
        mask = zoo.train_on_responses_only(
            None, tokenizer = tokenizer, return_function = True, **kwargs
        )
        trainer.train_dataset = trainer.train_dataset.map(mask, batched = True)
        return trainer

    trainer = _Trainer()
    trainer.processing_class, trainer.eval_dataset = tokenizer, None
    trainer.train_dataset = Dataset.from_dict(
        {
            "input_ids": [
                tokenizer(
                    tokenizer.apply_chat_template(c, tokenize = False), add_special_tokens = False
                )["input_ids"]
                for c in conversations
            ]
        }
    )
    with monkeypatch.context() as patched:
        patched.setattr(Dataset, "map", spy)
        if not quick:
            patched.setattr(cm, "_any_row", lambda dataset, check: True)
        trainer, applied = cm.apply_completion_masking(trainer, "unsloth/some-model", train_fn)
    assert applied is True
    return trainer.train_dataset[:], passes


@pytest.mark.parametrize("name", ["chatml", "gemma4"])
def test_clean_rows_are_not_rebuilt(name, monkeypatch):
    tokenizer = _tokenizer(name)
    rows, passes = _masked(tokenizer, [CLEAN] * 5, monkeypatch, quick = True)
    before, all_passes = _masked(tokenizer, [CLEAN] * 5, monkeypatch, quick = False)
    assert rows == before
    assert passes == [] and len(all_passes) == (1 if name == "chatml" else 2)


def test_one_row_with_a_quoted_marker_is_still_corrected(monkeypatch):
    tokenizer = _chatml_tokenizer()
    rows, passes = _masked(tokenizer, [CLEAN] * 5 + [QUOTED], monkeypatch, quick = True)
    before, _ = _masked(tokenizer, [CLEAN] * 5 + [QUOTED], monkeypatch, quick = False)
    assert rows == before and passes == ["_ignore_forged_markers"]
    trained = tokenizer.decode([label for label in rows["labels"][-1] if label != -100])
    assert "Sure." in trained and "note" not in trained


def test_unusual_datasets_are_read_row_by_row():
    never = lambda ids, starts: False
    rows = Dataset.from_dict({"input_ids": [[1, 2], [3], []]})
    assert cm._any_row(rows, never) is False
    assert cm._any_row(rows.with_format("torch"), never) is False
    assert cm._any_row(Dataset.from_dict({"input_ids": [[1], None]}), never) is True
    assert cm._any_row(Dataset.from_dict({"other": [1]}), never) is True
    assert cm._any_row(rows.with_transform(lambda batch: batch), never) is True
    assert cm._any_row(rows.to_iterable_dataset(), never) is True
    seen = []
    cm._any_row(
        rows.select([2, 1, 0]), lambda ids, starts: seen.append((*ids.tolist(), *starts.tolist()))
    )
    assert seen == [(3, 1, 2, 0, 0, 1)]


def test_a_corrected_row_keeps_targets_that_differ_from_its_input(monkeypatch):
    """gpt-oss reads <|end|> after an earlier answer and is trained to write <|return|> there."""
    zoo = pytest.importorskip("unsloth_zoo.dataset_utils")
    tokenizer = _chatml_tokenizer()
    end, stop = tokenizer.convert_tokens_to_ids("<|im_end|>"), tokenizer("~")["input_ids"][-1]
    original = zoo.train_on_responses_only

    def masker(*args, **kwargs):
        mask = original(*args, **kwargs)
        swap = lambda row: [stop if label == end else label for label in row]
        return lambda batch: {"labels": [swap(row) for row in mask(batch)["labels"]]}

    monkeypatch.setattr(zoo, "train_on_responses_only", masker)
    rows, passes = _masked(tokenizer, [CLEAN, QUOTED], monkeypatch, quick = True)
    assert passes == ["_ignore_forged_markers"]
    for labels in rows["labels"]:
        assert stop in labels and end not in labels
