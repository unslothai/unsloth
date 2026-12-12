# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Ulysses with more kv heads than cp that do not split over it (Phi-4's 40 / 10 at cp 4 or 8, 8 kv heads at
cp 3): whole kv groups are exchanged unevenly instead of being padded with zero heads. Outputs and gradients
match one process, and fewer bytes cross the all-to-all than on the padded path. CPU gloo ranks."""

import pytest
import torch
import torch.distributed as dist

from tests import test_ulysses as base

U = base.U


def _bytes_sent(fn):
    sent = [0]
    real = dist.all_to_all_single

    def counting(output, input, *args, **kwargs):
        sent[0] += input.numel() * input.element_size()
        return real(output, input, *args, **kwargs)

    dist.all_to_all_single = counting
    try:
        fn()
    finally:
        dist.all_to_all_single = real
    return sent[0]


def _worker(rank, world, cases):
    for n_heads, n_kv, raw_len, lengths, counts in cases:
        assert U.ulysses_uneven_kv_counts(n_heads, n_kv, world) == counts
        run = lambda: base._attention_worker(
            rank, world, n_heads, n_kv, raw_len, lengths, torch.float64
        )
        U.UNEVEN_HEADS = False
        before = U.PADDED_HEAD_CALLS[0]
        padded = _bytes_sent(run)
        assert U.PADDED_HEAD_CALLS[0] - before == 1
        U.UNEVEN_HEADS = True
        before = U.UNEVEN_HEAD_CALLS[0], U.PADDED_HEAD_CALLS[0]
        uneven = _bytes_sent(run)
        assert (U.UNEVEN_HEAD_CALLS[0], U.PADDED_HEAD_CALLS[0]) == (before[0] + 1, before[1])
        # Every exchanged head is a real one: the padded plan sends (kv_p * g_p) / (kv * g) times as much.
        p = U.ulysses_padded_head_plan(n_heads, n_kv, world)
        total = torch.tensor([padded, uneven], dtype = torch.int64)
        dist.all_reduce(total)
        if rank == 0:
            print(
                f"cp{world} {n_heads}/{n_kv}: padded {int(total[0])} B, uneven {int(total[1])} B",
                flush = True,
            )
        # Q, K, V and the output, forward and backward: bytes scale with 2 * heads + 2 * kv heads.
        assert int(total[1]) * (p.n_heads + p.n_kv_heads) == int(total[0]) * (n_heads + n_kv)
        assert int(total[1]) < int(total[0])


_CASES = {
    # (heads, kv heads, unpadded length, packed document lengths, kv heads per rank)
    3: [
        (16, 4, 3 * 4 + 2, None, [2, 1, 1]),
        (32, 8, 3 * 4 + 1, [4, 6, 3], [3, 3, 2]),  # packed documents
    ],
    4: [
        (40, 10, 4 * 4 + 3, None, [3, 3, 2, 2]),  # Phi-4
        (40, 10, 6 * 4 + 1, [5, 9, 11], [3, 3, 2, 2]),  # Phi-4, packed
        (15, 5, 4 * 3, None, [2, 1, 1, 1]),  # heads do not split over cp either
    ],
    8: [
        (40, 10, 8 * 2 + 3, None, [2, 2, 1, 1, 1, 1, 1, 1]),  # Phi-4 at cp 8
    ],
}


@pytest.mark.parametrize("world", [3, 4, 8])
def test_uneven_kv_groups_match_one_process_with_fewer_bytes(world):
    base._spawn(_worker, world, _CASES[world], start_method = "fork")


def test_uneven_kv_counts():
    counts = U.ulysses_uneven_kv_counts
    assert counts(40, 10, 8) == [2, 2, 1, 1, 1, 1, 1, 1]
    assert counts(32, 8, 6) == [2, 2, 1, 1, 1, 1]
    # Even splits, replication, and fewer kv heads than cp keep today's paths.
    for shape in [(32, 8, 4), (8, 1, 8), (14, 2, 4), (12, 3, 4), (8, 8, 1)]:
        assert counts(*shape) is None, shape
    # The busiest rank never holds more groups than the padded plan gives each rank.
    for n_kv in range(1, 33):
        for cp in range(2, 9):
            c = counts(n_kv * 2, n_kv, cp)
            if c is not None:
                p = U.ulysses_padded_head_plan(n_kv * 2, n_kv, cp)
                assert sum(c) == n_kv and max(c) * 2 <= p.plan.local_heads, (n_kv, cp)
