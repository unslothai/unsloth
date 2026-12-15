# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Packed Ulysses position ids: one range minus document starts equals per-document ranges, with no
launch per document."""

import random

import pytest
import torch

from tests import test_ulysses as base

U = base.U


def _per_document(lengths, total):
    pieces = [torch.arange(n) for n in lengths]
    if sum(lengths) < total:
        pieces.append(torch.arange(total - sum(lengths)))
    return torch.cat(pieces)[None]


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_document_positions_match_per_document_ranges(dtype):
    rng = random.Random(0)
    cases = [
        ([5], 5),
        ([5], 8),
        ([3, 0, 4], 7),
        ([0, 0], 3),
        ([], 4),
        ([1] * 9, 9),
        ([2, 7, 1], 16),
    ]
    for _ in range(200):
        lengths = [rng.randint(0, 40) for _ in range(rng.randint(1, 30))]
        cases.append((lengths, sum(lengths) + rng.choice([0, 0, 1, 17])))
    for lengths, total in cases + [([3] * 40, 125), ([0, 2] * 20, 40)]:
        got = U._document_positions(torch.tensor(lengths, dtype = dtype), total, "cpu")
        want = _per_document(lengths, total)
        assert got.dtype == want.dtype and got.shape == (1, total), (lengths, total)
        assert torch.equal(got, want), (lengths, total)
    # A plain list is accepted too.
    assert torch.equal(U._document_positions([2, 3], 6, "cpu"), _per_document([2, 3], 6))


def test_document_positions_refuse_lengths_that_do_not_fit():
    with pytest.raises(ValueError, match = "do not fit"):
        U._document_positions(torch.tensor([4, 5]), 8, "cpu")
    with pytest.raises(ValueError, match = "do not fit"):
        U._document_positions(torch.tensor([4, -1]), 8, "cpu")


def test_document_positions_launch_count_does_not_grow_with_documents():
    from torch.profiler import ProfilerActivity, profile

    lengths = torch.full((256,), 8)
    with profile(activities = [ProfilerActivity.CPU]) as prof:
        U._document_positions(lengths, 256 * 8 + 5, "cpu")
    ranges = sum(e.count for e in prof.key_averages() if e.key == "aten::arange")
    # One range on the head; one per document (257) before.
    assert ranges <= 2, ranges
