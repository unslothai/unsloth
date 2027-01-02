# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import os
import sys
import weakref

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


def _uneven_shards(
    monkeypatch,
    one_launch,
    at_step_1 = "launch",
):
    """Weights, states, optimizer and launches after 4 steps on shards of which some are uneven, empty or frozen."""
    bnb = pytest.importorskip("bitsandbytes")
    _load_native()
    from bitsandbytes.optim.optimizer import Optimizer2State
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import DTensor, Shard

    from unsloth.models import fsdp2_bnb_optim

    if not fsdp2_bnb_optim.bnb_steps_cpu_tensors():
        pytest.skip("this bitsandbytes cannot step CPU tensors")
    launches, how = [], []

    def launch(twin):  # stands in for the kernel, which needs a GPU
        if how[-1] == "raise":
            raise RuntimeError("launch failed")
        if how[-1] == "decline":
            return False
        for gindex, group in enumerate(twin.param_groups):
            for pindex, p in enumerate(group["params"]):
                twin.get_config(gindex, pindex, group)
                Optimizer2State.update_step(twin, group, p, gindex, pindex)
        launches.append(twin)
        return True

    monkeypatch.setattr(fsdp2_bnb_optim, "_launch_for", lambda *_: launch if one_launch else None)
    mesh = init_device_mesh("cpu", (1,))

    def shard(t, rows):
        shape = torch.Size((rows, *t.shape[1:]))
        stride = torch.empty(shape, device = "meta").stride()
        return DTensor.from_local(t, mesh, [Shard(0)], run_check = False, shape = shape, stride = stride)

    g = torch.Generator().manual_seed(0)
    # (rows here, rows of the weight, columns): frozen, uneven, empty, no gradient on some steps, plain sizes
    sizes = [(8, 16, 96), (17, 81, 96), (0, 4, 96), (40, 80, 64), (33, 33, 64), (0, 1, 7)]
    params = [
        torch.nn.Parameter(shard(torch.randn(n, cols, generator = g), rows), requires_grad = i > 0)
        for i, (n, rows, cols) in enumerate(sizes)
    ]
    groups = [
        dict(params = params[:3], weight_decay = 0.01),
        dict(params = params[3:], lr = 3e-3, weight_decay = 0.0),
    ]
    opt = bnb.optim.AdamW8bit(groups, lr = 1e-2, min_8bit_size = 1000)
    assert fsdp2_bnb_optim.localize_bnb_optimizer(opt)
    for step in range(4):
        for i, (p, (n, rows, cols)) in enumerate(zip(params, sizes)):
            grad = torch.randn(n, cols, generator = g) * 1e-2
            p.grad = None if i == 0 or (i == 3 and step % 2) else shard(grad, rows)
        how.append(at_step_1 if step == 1 else "launch")
        if how[-1] == "raise" and one_launch:
            with pytest.raises(RuntimeError, match = "launch failed"):
                opt.step()
            how.append("decline")
        opt.step()
        for group in opt.param_groups:
            group["lr"] *= 0.9
    weights = [p._local_tensor.detach() for p in params]
    return weights, [dict(opt.state.get(p, {})) for p in params], opt, launches


@pytest.mark.parametrize("at_step_1, count", [("launch", 4), ("decline", 3), ("raise", 3)])
def test_uneven_shards_step_like_one_by_one(one_rank, monkeypatch, at_step_1, count):  # noqa: F811
    weights, states, _, launches = _uneven_shards(monkeypatch, True, at_step_1)
    want, want_states, _, none = _uneven_shards(monkeypatch, False)
    assert len(launches) == count and not none
    assert [s.get("step") for s in states] == [None, 4, 4, 2, 4, 4]
    for a, b in zip(weights, want):
        assert torch.equal(a, b)
    for a, b in zip(states, want_states):
        assert a.keys() == b.keys()
        assert all(torch.equal(a[k], b[k]) if torch.is_tensor(a[k]) else a[k] == b[k] for k in a)


def test_a_load_frees_the_state_the_launch_held(one_rank, monkeypatch):  # noqa: F811
    _, states, opt, launches = _uneven_shards(monkeypatch, True)
    launches[-1].plan = [s for s in states if s]  # as the kernel's plans hold it
    saved = opt.state_dict()
    old = weakref.ref(states[1]["state1"])
    states.clear()
    launches.clear()
    assert old() is not None
    opt.load_state_dict(saved)
    assert old() is None


def test_overrides_by_position_do_not_reach_the_launch(one_rank, monkeypatch):  # noqa: F811
    *_, opt, launches = _uneven_shards(monkeypatch, True)
    monkeypatch.setitem(opt.mng.index2config, (0, 0), {"optim_bits": 32})  # the frozen weight's
    opt.step()
    twin = launches[-1]
    assert len(launches) == 5
    assert twin.get_config(0, 0, twin.param_groups[0])["optim_bits"] == 8
