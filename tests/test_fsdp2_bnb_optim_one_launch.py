# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_fsdp2_bnb_optim_shard_alias import one_rank  # noqa: E402, F401
from test_fsdp2_native_units import _load_native  # noqa: E402


def _train(
    monkeypatch,
    device,
    dtype = torch.float32,
    override = None,
):
    """(weights, reference weights, launches, single steps) of 4 steps on the shards of one rank."""
    bnb = pytest.importorskip("bitsandbytes")
    if not getattr(bnb, "__unsloth_shim__", False):
        pytest.skip(reason = "the launch belongs to Unsloth's bitsandbytes stand-in")
    _load_native()
    from bitsandbytes.optim import optimizer as stand_in
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import Shard, distribute_tensor

    from unsloth.models.fsdp2_bnb_optim import localize_bnb_optimizer

    mesh = init_device_mesh(device, (1,))
    g = torch.Generator().manual_seed(0)
    full = [torch.randn(*shape, generator = g) for shape in ((64, 96), (96,), (300, 32), (7,))]
    full = [t.to(device, dtype) for t in full]
    params = [torch.nn.Parameter(distribute_tensor(t, mesh, [Shard(0)])) for t in full]
    params.append(torch.nn.Parameter(torch.ones(5, device = device, dtype = dtype)))  # a plain tensor
    ref = [torch.nn.Parameter(t.clone()) for t in (*full, params[-1].detach())]
    groups = lambda xs: [dict(params = xs[:3], weight_decay = 0.01), dict(params = xs[3:], lr = 3e-3)]
    opt = bnb.optim.AdamW8bit(groups(params), lr = 1e-2, min_8bit_size = 1000)
    ref_opt = bnb.optim.AdamW8bit(groups(ref), lr = 1e-2, min_8bit_size = 1000)
    assert localize_bnb_optimizer(opt)
    if override is not None:
        opt.initialized = True
        monkeypatch.setitem(opt.mng.pid2config, id(params[0]), override)
    launches, single = [], []
    real, base_update = stand_in._multi_tensor_launch, stand_in.Optimizer2State.update_step

    def launch(optimizer, *args):
        if optimizer is ref_opt:
            return real(optimizer, *args)
        if device == "cpu":  # stands in for the kernel, which needs a GPU
            for gindex, group in enumerate(optimizer.param_groups):
                for pindex, p in enumerate(group["params"]):
                    base_update(optimizer, group, p, gindex, pindex)
            done = True
        else:
            done = real(optimizer, *args)
        launches.append((done, len([p for x in optimizer.param_groups for p in x["params"]])))
        return done

    def update_step(self, *args):
        single.append(self)
        return base_update(self, *args)

    monkeypatch.setattr(stand_in, "_multi_tensor_launch", launch)
    monkeypatch.setattr(stand_in.Optimizer2State, "update_step", update_step)
    for step in range(4):
        for i, (p, r) in enumerate(zip(params, ref)):
            grad = (torch.randn(r.shape, generator = g) * 1e-2).to(device, dtype)
            r.grad = grad
            p.grad = distribute_tensor(grad.clone(), mesh, [Shard(0)]) if i < 4 else grad.clone()
        opt.step()
        ref_opt.step()
    assert [opt.state[p]["step"] for p in params] == [4] * 5
    weights = [getattr(p, "_local_tensor", p).detach() for p in params]
    return weights, [r.detach() for r in ref], launches, [s for s in single if s is opt]


@pytest.mark.parametrize(
    "device, dtype",
    [
        ("cpu", torch.float32),
        pytest.param("cuda", torch.float32, marks = pytest.mark.gpu),
        pytest.param("cuda", torch.bfloat16, marks = pytest.mark.gpu),
    ],
)
def test_all_shards_step_in_one_launch(one_rank, monkeypatch, device, dtype):  # noqa: F811
    weights, want, launches, single = _train(monkeypatch, device, dtype)
    assert launches == [(True, 5)] * 4 and not single
    for w, r in zip(weights, want):
        assert torch.equal(w, r)


@pytest.mark.parametrize("override, together", [({"optim_bits": 32}, True), ({"lr": 1e-4}, False)])
def test_a_weight_with_its_own_options(one_rank, monkeypatch, override, together):  # noqa: F811
    *_, launches, single = _train(monkeypatch, "cpu", override = override)
    assert (len(launches), len(single)) == ((4, 0) if together else (0, 20))
