# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Qwen4's n-gram table trains in host RAM; NCCL carries no CPU tensors, so pipeline stages stage it on the GPU."""

import types

import pytest
import torch
from real_accelerator import has_real_cuda

from tests._rendezvous_port import free_port
from unsloth.models import pp_env, pp_native, tp_native


@pytest.fixture
def one_rank(monkeypatch):
    import torch.distributed as dist

    def start(backend):
        monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
        monkeypatch.setenv("MASTER_PORT", str(free_port()))
        dist.init_process_group(backend, rank = 0, world_size = 1)
        return dist.group.WORLD

    yield start
    if dist.is_initialized():
        dist.destroy_process_group()


def _all_from_stage_0(monkeypatch):
    import torch.distributed as dist
    def gather(
        out,
        own,
        group = None,
    ):
        out[:] = [own, []]

    monkeypatch.setattr(dist, "all_gather_object", gather)


def _stage(
    model,
    group,
    device,
    kept = (),
):
    # Two stages on paper, so the exchange runs in one process.
    return types.SimpleNamespace(
        model = model, group = group, num_stages = 2, _global_ranks = [0, 0], device = device, _kept = kept
    )


@pytest.fixture
def staged(monkeypatch):
    seen = []
    monkeypatch.setattr(tp_native, "_flag_device", lambda group = None: torch.device("cuda", 0))
    monkeypatch.setattr(
        tp_native,
        "_collective_in_slices",
        lambda tensor, device, op: seen.append(tensor.data_ptr()),
    )
    return seen


def test_the_start_sync_stages_host_weights(one_rank, staged):
    group, model = one_rank("gloo"), torch.nn.Embedding(8, 4)
    weight = model.weight.data_ptr()
    pp_native._sync_trainable(model, group, 0)
    assert staged == [weight]
    pp_native._sync_trainable(model, group, 0, {id(model.weight): {0, 1}})
    assert staged == [weight, weight]


def test_the_replica_sync_stages_host_weights(one_rank, staged, monkeypatch):
    group, model = one_rank("gloo"), torch.nn.Embedding(8, 4)
    _all_from_stage_0(monkeypatch)
    pp_env._sync_trained(_stage(model, group, torch.device("cpu")), ["weight"])
    assert staged == [model.weight.data_ptr()]


def test_a_replica_leaves_host_weights_in_host_ram():
    # meta stands in for the GPU; the live linear cannot come back from it, so the offload skips it.
    table, live = torch.nn.Embedding(8, 4), torch.nn.Linear(4, 4, device = "meta")
    table.register_buffer("scale", torch.ones(1))
    layer = torch.nn.ModuleDict(
        {"table": table, "proj": live, "far": torch.nn.BatchNorm1d(4, affine = False)}
    )
    host = table.weight, table.scale
    far = layer["far"]
    layer["far"] = torch.nn.Identity()
    stage = _stage(live, None, torch.device("meta"), [(None, None, layer, None)])
    pp_env.offload_kept(stage)
    layer["far"] = far  # tensors the offload brought to the CPU
    assert pp_env._kept_bytes(stage) == sum(b.nbytes for b in far.buffers())
    pp_env._move(layer, stage.device, pp_env._host_ids(stage))
    assert table.weight is host[0] and table.scale is host[1]
    assert host[0].device.type == host[1].device.type == "cpu"
    assert all(b.device.type == "meta" for b in far.buffers())


@pytest.mark.gpu
@pytest.mark.skipif(not has_real_cuda(), reason = "needs a CUDA GPU")
def test_host_weights_cross_nccl(one_rank, monkeypatch):
    group = one_rank("nccl")
    model = torch.nn.ModuleList([torch.nn.Embedding(8, 4), torch.nn.Linear(4, 4).cuda()])
    before = [p.detach().clone() for p in model.parameters()]
    pp_native._sync_trainable(model, group, 0)
    names = [name for name, _ in model.named_parameters()]
    _all_from_stage_0(monkeypatch)
    pp_env._sync_trained(_stage(model, group, torch.device("cuda", 0)), names)
    assert all(torch.equal(a, b) for a, b in zip(before, model.parameters()))
    assert model[0].weight.device.type == "cpu"
