# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import torch
import torch.distributed as dist

from tests import test_ulysses as base

U = base.U


def _worker(rank, world):
    real = dist.all_to_all_single
    seen = []

    def recording(output, input, *args, **kwargs):
        seen.append((input.data_ptr(), output.data_ptr()))
        return real(output, input, *args, **kwargs)

    dist.all_to_all_single = recording
    try:
        # A one-row head split is already rank-major and is sent as is.
        x = torch.randn(1, 2 * world, 3, 4, dtype = torch.float64)
        y = U._all_to_all(x, 1, 2, None)
        assert seen[-1][0] == x.data_ptr()
        back = U._all_to_all(y, 2, 1, None)
        assert back.data_ptr() == seen[-1][1]
        assert torch.equal(back, x)
        full = torch.randn(1, 2 * world, 3 * world, 4, dtype = torch.float64)
        local = full[:, :, rank * 3 : (rank + 1) * 3].clone().requires_grad_(True)
        out = U.seq_to_head(local, None)
        assert torch.equal(out, full[:, rank * 2 : (rank + 1) * 2])
        out.backward(torch.ones_like(out))
        assert torch.equal(local.grad, torch.ones_like(local))
    finally:
        dist.all_to_all_single = real


def test_rank_major_exchange_sends_and_returns_without_copies():
    base._spawn(_worker, 2, start_method = "fork")
