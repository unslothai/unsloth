# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Tensor / expert parallel MoE combine is bitwise repeatable.

The sharded experts gather each token's rows for its local experts and sum the expert outputs back per token. With
index_select / index_add the sum (and the input gradient's) runs on CUDA atomics, so a token routed to several local
experts adds them in a different order every run: Inkling-2-Mini's step-0 loss moved by up to 4.7e-3 (TP) and 2.4e-3
(EP) between identical runs on 2x T4. The combine is a sorted accumulate (index_put_ accumulate) now.

CPU: the helpers equal index_select / index_add. CUDA (single-rank NCCL group): `_sharded_experts` and `_ep_experts`
give the same output and input gradient bit for bit over repeated calls with many experts per token."""

import os
import socket
import types

import pytest
import torch

from unsloth.models import ep_native, tp_native


def test_rows_helpers_match_index_ops_cpu():
    torch.manual_seed(0)
    rows, H = 37, 16
    index = torch.randint(0, rows, (300,)).sort().values
    src = torch.randn(300, H, dtype = torch.float64, requires_grad = True)
    x = torch.randn(rows, H, dtype = torch.float64, requires_grad = True)

    y = tp_native._rows_sum(rows, index, src)
    ref = src.new_zeros((rows, H)).index_add(0, index, src)
    assert torch.allclose(y, ref, rtol = 0, atol = 1e-12)
    g = torch.randn(rows, H, dtype = torch.float64)
    (gs,) = torch.autograd.grad(y, src, g)
    (gr,) = torch.autograd.grad(ref, src, g)
    assert torch.equal(gs, gr)

    xc = tp_native._rows_gather(x, index)
    assert torch.equal(xc, x.index_select(0, index))
    gc = torch.randn_like(xc)
    (gx,) = torch.autograd.grad(xc, x, gc)
    (gxr,) = torch.autograd.grad(x.index_select(0, index), x, gc)
    assert torch.allclose(gx, gxr, rtol = 0, atol = 1e-12)


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope = "module")
def nccl_group():
    import torch.distributed as dist

    if not torch.cuda.is_available() or not dist.is_nccl_available():
        pytest.skip("needs CUDA + NCCL")
    created = False
    if not dist.is_initialized():
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", str(_free_port()))
        torch.cuda.set_device(0)
        dist.init_process_group("nccl", rank = 0, world_size = 1)
        created = True
    yield dist.new_group([0], backend = "nccl")
    if created:
        dist.destroy_process_group()


def _prior(E, H):
    torch.manual_seed(1)
    w = torch.randn(E, H, H, device = "cuda") / H**0.5

    def prior(xc, ic, wc):
        # One expert per row (what the sharded call hands the experts): a per-expert matmul, routing-weighted.
        return torch.bmm(xc.unsqueeze(1), w[ic[:, 0]]).squeeze(1) * wc

    return prior


def _routing(tokens, E, k, seed):
    g = torch.Generator(device = "cuda").manual_seed(seed)
    index = torch.rand(tokens, E, device = "cuda", generator = g).topk(k, -1).indices
    weights = torch.rand(tokens, k, device = "cuda", generator = g)
    return index, weights


def _repeat(
    call,
    x0,
    n = 6,
):
    outs = []
    for _ in range(n):
        x = x0.clone().requires_grad_(True)
        y = call(x)
        (gx,) = torch.autograd.grad(y, x, torch.ones_like(y))
        outs.append((y.detach(), gx))
    return outs


def test_tp_sharded_experts_repeatable_cuda(nccl_group):
    E, k, H, tokens = 16, 8, 64, 8192
    shard = types.SimpleNamespace(
        leaf = None, group = nccl_group, experts = E, lo = 0, hi = E, per_rank = E, swaps = ()
    )
    prior = _prior(E, H)
    index, weights = _routing(tokens, E, k, 2)
    x0 = torch.randn(tokens, H, device = "cuda")
    outs = _repeat(lambda x: tp_native._sharded_experts(shard, prior, x, index, weights), x0)
    for y, gx in outs[1:]:
        assert torch.equal(
            y, outs[0][0]
        ), "tensor parallel expert combine differs between identical calls"
        assert torch.equal(
            gx, outs[0][1]
        ), "tensor parallel expert input gradient differs between identical calls"


def test_ep_experts_repeatable_cuda(nccl_group):
    E, k, H, tokens = 16, 8, 64, 8192
    shard = types.SimpleNamespace(
        leaf = None, group = nccl_group, experts = E, ep = 1, lo = 0, hi = E, per_rank = E, swaps = (), calls = 0
    )
    prior = _prior(E, H)
    index, weights = _routing(tokens, E, k, 3)
    x0 = torch.randn(tokens, H, device = "cuda")
    outs = _repeat(lambda x: ep_native._ep_experts(shard, prior, x, index, weights), x0)
    for y, gx in outs[1:]:
        assert torch.equal(y, outs[0][0]), "expert parallel combine differs between identical calls"
        assert torch.equal(
            gx, outs[0][1]
        ), "expert parallel input gradient differs between identical calls"
