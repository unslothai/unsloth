# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Adafactor on cut bf16 weights: every resume path keeps the float32 means, and host tensors reach NCCL on the GPU."""

import copy

import pytest
import torch
import torch.distributed as dist
from transformers.optimization import Adafactor

from unsloth.models import adafactor_sharded, ep_native, shard_axes, tp_native


@pytest.fixture
def installed(monkeypatch):
    monkeypatch.setattr(Adafactor, "step", Adafactor.step)
    monkeypatch.setattr(Adafactor, "load_state_dict", Adafactor.load_state_dict)
    assert adafactor_sharded.install_sharded_adafactor()


def _optimizer(p):
    return Adafactor([p], lr = 1e-2, scale_parameter = False, relative_step = False, beta1 = 0.9)


def _direct(optimizer, saved):
    optimizer.load_state_dict(state_dict = saved)


def _expert_parallel(optimizer, saved):
    ep_native._load_rank_optimizer(None, optimizer, None, payload = {"optimizer": saved})


def _tensor_parallel(optimizer, saved):
    tp_native._load_optimizer_local_state(optimizer, dict(saved, dtensor = []))


@pytest.mark.parametrize("load", [_direct, _expert_parallel, _tensor_parallel])
def test_a_resume_keeps_the_float32_means(installed, load):
    torch.manual_seed(0)
    p = torch.nn.Parameter(torch.randn(6, 4, dtype = torch.bfloat16))
    optimizer = _optimizer(p)
    p.grad = torch.randn_like(p)
    optimizer.step()
    saved = copy.deepcopy(optimizer.state_dict())
    means = ("exp_avg", "exp_avg_sq_row", "exp_avg_sq_col")
    assert all(saved["state"][0][k].dtype == torch.float32 for k in means)

    q = torch.nn.Parameter(p.detach().clone())
    q._unsloth_ep = (0, 1, 1, 12, 12, 2)
    resumed = _optimizer(q)
    load(resumed, saved)
    for key in means:
        assert resumed.state[q][key].dtype == torch.float32, key
        assert torch.equal(resumed.state[q][key], saved["state"][0][key]), key


@pytest.mark.parametrize(
    "backend, device, wire",
    [("nccl", "cpu", "cuda:0"), ("gloo", "cpu", "cpu"), ("nccl", "cuda:0", "cuda:0")],
)
def test_host_tensors_are_reduced_where_the_backend_can(monkeypatch, backend, device, wire):
    monkeypatch.setattr(dist, "get_backend", lambda group: backend)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    assert shard_axes.wire_device(None, torch.device(device)) == torch.device(wire)


def test_the_sums_go_through_the_wire_device(monkeypatch):
    asked = []
    monkeypatch.setattr(
        adafactor_sharded, "wire_device", lambda group, device: asked.append(group) or device
    )
    monkeypatch.setattr(dist, "all_reduce", lambda t, op, group: t.mul_(2))
    a, b = torch.ones(3), torch.ones(())
    adafactor_sharded._all_reduce([(a, ["g"]), (b, ["g"])])
    assert asked == ["g"] and a.tolist() == [2, 2, 2] and b.item() == 2


def test_new_state_stays_where_the_weight_is(monkeypatch):
    # FSDP2's CPU offload: DTensor.from_local moves a host tensor to the mesh's GPU, away from its weight and gradient.
    from types import SimpleNamespace

    import torch.distributed.tensor as dt

    class _Moved:
        def __init__(self, local, *args, **kwargs):
            self._local_tensor = local.clone()

        from_local = classmethod(lambda cls, *args, **kwargs: cls(*args, **kwargs))

    monkeypatch.setattr(dt, "DTensor", _Moved)
    part = adafactor_sharded._Part()
    part.axes = SimpleNamespace(dtensor = True, shape = (6, 4))
    part.p = SimpleNamespace(ndim = 2, placements = (dt.Shard(0),), device_mesh = None)
    for key, shape in (("exp_avg", (3, 4)), ("exp_avg_sq_row", (3,)), ("exp_avg_sq_col", (4,))):
        local = torch.zeros(shape)
        assert adafactor_sharded._state_like(part, local, key)._local_tensor is local, key


def test_a_later_step_keeps_the_state_it_has():
    # With FSDP2's CPU offload the state's DTensor reports the mesh's GPU while its local tensor is in RAM.
    from types import SimpleNamespace

    p = torch.nn.Parameter(torch.zeros(6, 4, dtype = torch.bfloat16))
    p.grad = torch.ones_like(p)
    shapes = {"exp_avg": (6, 4), "exp_avg_sq_row": (6,), "exp_avg_sq_col": (4,)}
    kept = {
        key: SimpleNamespace(
            _local_tensor = torch.zeros(shape), device = torch.device("cuda:0"), dtype = torch.float32
        )
        for key, shape in shapes.items()
    }
    optimizer = SimpleNamespace(state = {p: {"step": 1, **kept}})
    group = {"beta1": 0.9, "eps": (1e-30, 1e-3)}
    adafactor_sharded._begin(optimizer, group, p, shard_axes.ShardAxes([], p.shape, False))
    assert all(optimizer.state[p][key] is value for key, value in kept.items())
