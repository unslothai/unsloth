# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_fsdp2_native_units import _load_native  # noqa: E402


@pytest.fixture
def one_rank(tmp_path):
    import torch.distributed as dist

    if dist.is_initialized():
        pytest.skip("a process group is already up")
    # FileStore, not HashStore: Windows torch builds ship no torch.distributed.HashStore.
    store = dist.FileStore(str(tmp_path / "store"), 1)
    dist.init_process_group("gloo", store = store, rank = 0, world_size = 1)
    try:
        yield
    finally:
        dist.destroy_process_group()


def test_local_shard_alias_is_the_same_object_every_step(one_rank, monkeypatch):
    bnb = pytest.importorskip("bitsandbytes")
    _load_native()
    from torch.distributed.device_mesh import init_device_mesh

    try:
        from torch.distributed.tensor import Shard, distribute_tensor
    except ImportError:
        pytest.skip(
            reason = "torch < 2.5 has no public torch.distributed.tensor, so no DTensor shards to alias"
        )

    from unsloth.models import fsdp2_bnb_optim
    from unsloth.models.fsdp2_bnb_optim import bnb_steps_cpu_tensors, localize_bnb_optimizer

    if not bnb_steps_cpu_tensors():
        pytest.skip("this bitsandbytes cannot step CPU tensors")
    mesh = init_device_mesh("cpu", (1,))
    g = torch.Generator().manual_seed(0)
    full = [torch.randn(64, 32, generator = g), torch.randn(96, generator = g)]
    params = [torch.nn.Parameter(distribute_tensor(t, mesh, [Shard(0)])) for t in full]
    ref = [torch.nn.Parameter(t.clone()) for t in full]
    opt = bnb.optim.AdamW8bit(params, lr = 1e-2, min_8bit_size = 0)
    ref_opt = bnb.optim.AdamW8bit(ref, lr = 1e-2, min_8bit_size = 0)
    assert localize_bnb_optimizer(opt)
    seen = []
    base_update = bnb.optim.optimizer.Optimizer2State.update_step

    def update_step(self, group, p, gindex, pindex):
        if self is opt:
            seen.append(p)
        return base_update(self, group, p, gindex, pindex)

    monkeypatch.setattr(bnb.optim.optimizer.Optimizer2State, "update_step", update_step)
    for step in range(3):
        for p, r in zip(params, ref):
            gr = torch.randn(r.shape, generator = g) * 1e-2
            r.grad = gr
            p.grad = distribute_tensor(gr.clone(), mesh, [Shard(0)])
        opt.step()
        ref_opt.step()
    assert len(seen) == 6
    for i in range(2):
        assert seen[i] is seen[i + 2] is seen[i + 4], i
        assert seen[i].grad is None
    for p, r in zip(params, ref):
        assert torch.equal(p.to_local(), r.detach())
    local = params[0]._local_tensor
    first = fsdp2_bnb_optim._shard_alias(local)
    assert fsdp2_bnb_optim._shard_alias(local) is first
    local.set_(local.detach().clone())
    assert fsdp2_bnb_optim._shard_alias(local) is not first
    before = len(fsdp2_bnb_optim._SHARD_ALIASES)
    tmp = torch.zeros(4)
    fsdp2_bnb_optim._shard_alias(tmp)
    assert len(fsdp2_bnb_optim._SHARD_ALIASES) == before + 1
    del tmp
    assert len(fsdp2_bnb_optim._SHARD_ALIASES) == before


def test_shard_alias_compiles_without_a_graph_break():
    _load_native()
    from unsloth.models import fsdp2_bnb_optim

    local = torch.zeros(8)
    fsdp2_bnb_optim._shard_alias(local)  # warmed: a cache hit in eager
    torch._dynamo.reset()

    def update(x):
        fsdp2_bnb_optim._shard_alias(x).add_(1)
        return x * 2

    step = torch.compile(update, fullgraph = True, dynamic = True, backend = "eager")
    assert torch.equal(step(local), torch.full((8,), 2.0))
    local.set_(local.detach().clone())  # rebound storage: the update must land in the new one
    assert torch.equal(step(local), torch.full((8,), 4.0))
    assert torch.equal(local, torch.full((8,), 2.0))
    torch._dynamo.reset()
