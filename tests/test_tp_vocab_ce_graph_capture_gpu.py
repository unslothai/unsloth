# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Vocab-parallel CE (ignored-row compaction on by default) captured fwd + bwd in torch.cuda.graph
on a single-rank NCCL group: capture must not hit the host-syncing nonzero, and replay must match eager."""

import os
import sys

import pytest
import torch

pytestmark = pytest.mark.gpu

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_tp_native_oracle import REPO, tpn  # noqa: E402


@pytest.fixture
def nccl_group(tmp_path):
    import torch.distributed as dist

    if not torch.cuda.is_available() or not dist.is_nccl_available():
        pytest.skip("needs CUDA and NCCL")
    if dist.is_initialized():
        pytest.skip("a default process group is already initialized")
    torch.cuda.set_device(0)
    dist.init_process_group(
        "nccl", init_method = f"file://{tmp_path / 'store'}", rank = 0, world_size = 1
    )
    try:
        yield dist.group.WORLD
    finally:
        dist.destroy_process_group()


def test_tp_native_imported_from_this_tree():
    assert os.path.abspath(tpn.__file__).startswith(os.path.join(REPO, "unsloth")), tpn.__file__


@pytest.mark.parametrize("compact", ["0", "1"])
def test_vocab_ce_cuda_graph_capture(nccl_group, monkeypatch, compact):
    import torch.distributed as dist

    monkeypatch.setenv("UNSLOTH_TP_VOCAB_CE_COMPACT", compact)
    torch.manual_seed(17)
    head = torch.nn.Linear(8, 32, bias = False, device = "cuda", dtype = torch.float16)
    head._unsloth_tp_group = nccl_group
    head._unsloth_vocab_rows = (0, 32, 32)
    x = torch.randn(2, 12, 8, device = "cuda", dtype = torch.float16, requires_grad = True)
    labels = torch.arange(24, device = "cuda").view(2, 12) % 32
    labels[:, :8] = -100

    def step():
        loss = tpn.vocab_parallel_cross_entropy(head, x, labels, chunk_tokens = 8)
        loss.backward()
        return loss

    dist.all_reduce(torch.ones(1, device = "cuda"))
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            head.zero_grad(set_to_none = True)
            x.grad = None
            rows0 = tpn.VOCAB_PARALLEL_CALLS["rows"]
            eager = step()
            eager_rows = tpn.VOCAB_PARALLEL_CALLS["rows"] - rows0
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    # Eager still compacts when enabled: 2 x 11 shifted labels, 4 kept per row.
    assert eager_rows == (8 if compact == "1" else 24)
    eager_loss, eager_grad = eager.detach().clone(), x.grad.clone()

    x.grad.zero_()
    head.weight.grad.zero_()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        loss = step()
    x.grad.zero_()
    head.weight.grad.zero_()
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(loss, eager_loss, atol = 1e-3, rtol = 1e-3)
    torch.testing.assert_close(x.grad, eager_grad, atol = 1e-3, rtol = 1e-3)
