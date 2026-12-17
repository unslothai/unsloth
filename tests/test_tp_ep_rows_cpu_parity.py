# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Off CUDA the TP / EP row helpers keep index_add_ / index_select: CPU index_put_ accumulate sums in the
storage dtype (fp16 overflow, bf16 drops small terms) and with parallel atomics (not bitwise repeatable)."""

import pytest
import torch

from unsloth.models import tp_native


@pytest.mark.parametrize(
    "dtype, values",
    [
        (torch.float16, [40000, 40000, -40000, -40000]),
        (torch.bfloat16, [256, 1, 1, 1, 1, 1, 1, 1]),
    ],
)
def test_rows_sum_cpu_low_precision_matches_index_add(dtype, values):
    src = torch.tensor(values, dtype = dtype)[:, None]
    index = torch.zeros(len(values), dtype = torch.long)
    ref = src.new_zeros((1, 1)).index_add_(0, index, src)
    assert torch.isfinite(ref).all()
    assert torch.equal(tp_native._rows_sum(1, index, src), ref)
    assert torch.equal(tp_native._rows_add_(src.new_zeros((1, 1)), index, src), ref)


def test_rows_helpers_cpu_bitwise_repeatable():
    threads = torch.get_num_threads()
    torch.set_num_threads(8)
    try:
        torch.manual_seed(0)
        T, H, R = 8192, 64, 8
        index = torch.arange(T).repeat(R)  # EP sends rows grouped by destination rank
        src = torch.randn(T * R, H)
        x = torch.randn(T, H, requires_grad = True)
        g = torch.randn(T * R, H)
        sums, grads = [], []
        for _ in range(6):
            sums.append(tp_native._rows_sum(T, index, src))
            (gx,) = torch.autograd.grad(tp_native._rows_gather(x, index), x, g)
            grads.append(gx)
        assert all(torch.equal(sums[0], s) for s in sums[1:])
        assert all(torch.equal(grads[0], gr) for gr in grads[1:])
        assert torch.equal(sums[0], src.new_zeros((T, H)).index_add_(0, index, src))
    finally:
        torch.set_num_threads(threads)
