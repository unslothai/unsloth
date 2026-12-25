# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Row lengths come from the stored offsets: the same numbers, order and errors as reading every row."""

import random

import pytest
import torch
from datasets import Dataset
from transformers.trainer_pt_utils import DistributedLengthGroupedSampler, LengthGroupedSampler

from unsloth.utils.token_budget import _stored_lengths, patch_length_grouped_samplers

patch_length_grouped_samplers()


def _rows(n = 300):
    rng = random.Random(0)
    ids = [[1] * rng.randint(0, 40) for _ in range(n)]
    return Dataset.from_dict({"input_ids": ids, "labels": ids, "text": ["a"] * n})


def _shapes():
    rows = _rows()
    return {
        "plain": rows,
        "shuffled": rows.shuffle(seed = 1),
        "filtered": rows.filter(lambda row: len(row["input_ids"]) > 5),
        "selected": rows.select([5, 5, 2]),
        "torch": rows.with_format("torch"),
        "columns": rows.with_format("numpy", columns = ["input_ids"]),
    }


@pytest.fixture
def no_rows(monkeypatch):
    def refuse(self, *args, **kwargs):
        raise AssertionError("rows were read")

    monkeypatch.setattr(Dataset, "__iter__", refuse)
    monkeypatch.setattr(Dataset, "__getitem__", refuse)


@pytest.mark.parametrize("name", sorted(_shapes()))
def test_the_order_is_the_same_and_no_row_is_read(name, request):
    dataset = _shapes()[name]
    lengths = [len(row["input_ids"]) for row in dataset]
    order = lambda sampler: (torch.manual_seed(3), list(sampler))[1]
    grouped = order(LengthGroupedSampler(4, lengths = lengths))
    shared = dict(num_replicas = 2, rank = 1, seed = 5)
    split = list(DistributedLengthGroupedSampler(4, lengths = lengths, **shared))
    request.getfixturevalue("no_rows")
    assert _stored_lengths(dataset) == lengths
    assert order(LengthGroupedSampler(4, dataset = dataset, model_input_name = "input_ids")) == grouped
    assert order(LengthGroupedSampler(4, dataset)) == grouped
    assert list(DistributedLengthGroupedSampler(4, dataset = dataset, **shared)) == split


def test_other_datasets_are_read_as_before():
    rows = _rows(20)
    longer = rows.with_transform(
        lambda batch: {"input_ids": [ids + [1] for ids in batch["input_ids"]]}
    )
    assert _stored_lengths(longer) is None
    assert LengthGroupedSampler(4, dataset = longer).lengths == [
        len(ids) + 1 for ids in rows["input_ids"]
    ]
    plain = [{"input_ids": [1, 2]}, {"input_ids": [1]}]
    assert LengthGroupedSampler(1, dataset = plain).lengths == [2, 1]
    assert _stored_lengths(rows.to_iterable_dataset()) is None
    assert _stored_lengths(Dataset.from_dict({"input_ids": [[1], None]})) is None
    assert _stored_lengths(Dataset.from_dict({"input_ids": ["ab", "c"]})) is None


def test_given_lengths_and_errors_stay():
    rows = _rows(20)
    assert LengthGroupedSampler(4, dataset = rows, lengths = [7] * 20).lengths == [7] * 20
    named = LengthGroupedSampler(4, dataset = rows, model_input_name = "labels")
    assert named.lengths == [len(ids) for ids in rows["labels"]]
    with pytest.raises(ValueError, match = "input_ids"):
        LengthGroupedSampler(4, dataset = rows.with_format(None, columns = ["text"]))
    with pytest.raises(ValueError, match = "input_ids"):
        LengthGroupedSampler(4, dataset = rows.remove_columns("input_ids"))
    with pytest.raises(ValueError, match = "provided"):
        LengthGroupedSampler(4)
