# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""State offload host pin budget (per local rank) and train-end unpinning; CPU only, pinning mocked."""

import importlib.util
import os

import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PATH = os.path.join(_ROOT, "unsloth", "optimizers", "state_offload.py")
_GIB = 1 << 30


def _module():
    spec = importlib.util.spec_from_file_location("_unsloth_state_offload_budget", _PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _FakePin:
    """torch.empty whose pin_memory=True allocations succeed (unpinned) and are recorded."""

    def __init__(self):
        self.real = torch.empty
        self.pinned = []

    def __call__(
        self,
        *args,
        pin_memory = False,
        **kwargs,
    ):
        out = self.real(*args, **kwargs)
        if pin_memory:
            self.pinned.append(out)
        return out

    def is_pinned(self, t):
        return any(t is x for x in self.pinned)


def _host(module, monkeypatch, total_gib, available_gib):
    monkeypatch.setattr(
        module, "_host_memory", lambda: (int(total_gib * _GIB), int(available_gib * _GIB))
    )


def test_budget_is_this_ranks_share_after_reserve(monkeypatch):
    module = _module()
    monkeypatch.delenv("UNSLOTH_OFFLOAD_OPTIMIZER_STATE_PIN_GB", raising = False)
    _host(module, monkeypatch, 32, 20)
    reserve = int(32 * _GIB * 0.15)  # 4.8 GiB beats the 4 GiB floor
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "1")
    assert module._pin_budget_bytes() == 20 * _GIB - reserve
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    assert module._pin_budget_bytes() == (20 * _GIB - reserve) // 4
    # A 16 GB host with 3 GB free has nothing to pin after its 4 GB reserve.
    _host(module, monkeypatch, 16, 3)
    assert module._pin_budget_bytes() == 0
    monkeypatch.setenv("UNSLOTH_OFFLOAD_OPTIMIZER_STATE_PIN_GB", "2")
    assert module._pin_budget_bytes() == 2 * _GIB
    monkeypatch.setenv("UNSLOTH_OFFLOAD_OPTIMIZER_STATE_PIN_GB", "0")
    assert module._pin_budget_bytes() == 0

    def broken():
        raise OSError("no psutil")

    monkeypatch.delenv("UNSLOTH_OFFLOAD_OPTIMIZER_STATE_PIN_GB")
    monkeypatch.setattr(module, "_host_memory", broken)
    assert module._pin_budget_bytes() is None


def _offloader(
    module,
    n,
    numel = 256,
):
    params = [torch.nn.Parameter(torch.zeros(numel)) for _ in range(n)]
    optimizer = torch.optim.SGD(params, lr = 0.1)
    return module._StateOffloader(optimizer, pin_memory = True), params


def test_state_past_the_budget_stays_pageable(monkeypatch):
    module = _module()
    fake = _FakePin()
    monkeypatch.setattr(torch, "empty", fake)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    monkeypatch.delenv("UNSLOTH_OFFLOAD_OPTIMIZER_STATE_PIN_GB", raising = False)
    offloader, params = _offloader(module, 4)
    per = 256 * 4
    # Two ranks share 4 KiB of free RAM after the reserve: each may pin 2 KiB = two of its four buffers.
    monkeypatch.setattr(module, "_host_memory", lambda: (8 * per, 4 * per + 4 * _GIB))
    monkeypatch.setattr(
        module, "_pin_budget_bytes", lambda: (4 * per) // module._local_world_size()
    )
    buffers = [
        offloader._host_buffer(p, "exp_avg", torch.full((256,), float(i)))
        for i, p in enumerate(params)
    ]
    assert [fake.is_pinned(b) for b in buffers] == [True, True, False, False]
    assert sum(offloader.pinned.values()) == 2 * per
    for i, b in enumerate(buffers):
        assert torch.equal(b, torch.full((256,), float(i)))
    # Over the cap is not a transient failure: later steps neither retry nor count pin failures.
    pins = len(fake.pinned)
    for step in range(3):
        for p in params:
            offloader._host_buffer(p, "exp_avg", torch.full((256,), float(step)))
    assert len(fake.pinned) == pins and offloader.pin_failures == 0
    assert offloader.pageable == {(p, "exp_avg"): module._PIN_ATTEMPTS for p in params[2:]}


def test_zero_budget_never_pins_tiles(monkeypatch):
    module = _module()
    fake = _FakePin()
    monkeypatch.setattr(torch, "empty", fake)
    monkeypatch.setenv("UNSLOTH_OFFLOAD_OPTIMIZER_STATE_PIN_GB", "0")
    offloader, params = _offloader(module, 1)
    buffer = offloader._empty_host((params[0], "exp_avg"), (16,), torch.float32)
    assert not fake.is_pinned(buffer) and offloader.pinned == {}


def test_release_pinned_keeps_values_and_repins_on_next_step(monkeypatch):
    module = _module()
    fake = _FakePin()
    monkeypatch.setattr(torch, "empty", fake)
    monkeypatch.setenv("UNSLOTH_OFFLOAD_OPTIMIZER_STATE_PIN_GB", "1")
    offloader, params = _offloader(module, 3)
    state = offloader.optimizer.state
    host = torch.device("cpu")
    for i, p in enumerate(params):
        state[p]["exp_avg"] = torch.full((256,), float(i))
        state[p]["pair"] = [torch.full((256,), float(-i)), 7]
    offloader.offload(device_of = lambda param, key, local: host)
    pinned_before = {e: offloader.buffers[e] for e in offloader.pinned}
    assert len(pinned_before) == 6 and all(fake.is_pinned(b) for b in pinned_before.values())

    released = offloader.release_pinned()
    assert released == 6 * 256 * 4 and offloader.pinned == {}
    for i, p in enumerate(params):
        assert not fake.is_pinned(state[p]["exp_avg"])
        assert state[p]["exp_avg"] is offloader.buffers[(p, "exp_avg")]
        assert torch.equal(state[p]["exp_avg"], torch.full((256,), float(i)))
        assert (
            torch.equal(state[p]["pair"][0], torch.full((256,), float(-i)))
            and state[p]["pair"][1] == 7
        )
    assert all(offloader.pageable[e] == 0 for e in pinned_before)
    assert offloader.release_pinned() == 0

    # Training resumes: the next offload pins the state again with the stepped values.
    for p in params:
        state[p]["exp_avg"].add_(1)
    offloader.offload(device_of = lambda param, key, local: host)
    assert len(offloader.pinned) == 6 and offloader.pageable == {}
    for i, p in enumerate(params):
        assert fake.is_pinned(state[p]["exp_avg"])
        assert torch.equal(state[p]["exp_avg"], torch.full((256,), float(i + 1)))


class _Trainer:
    def __init__(self, optimizer):
        self.optimizer = optimizer
        self.callbacks = []

    def create_scheduler(
        self,
        num_training_steps = 0,
        optimizer = None,
    ):
        return None

    def add_callback(self, callback):
        self.callbacks.append(callback)


def test_trainer_unpins_at_train_end(monkeypatch):
    module = _module()
    monkeypatch.setenv("UNSLOTH_OFFLOAD_OPTIMIZER_STATE", "1")
    params = [torch.nn.Parameter(torch.zeros(4))]
    optimizer = torch.optim.SGD(params, lr = 0.1)
    offloader = module._StateOffloader(optimizer)
    optimizer._unsloth_state_offloader = offloader
    calls = []
    monkeypatch.setattr(offloader, "release_pinned", lambda: calls.append(1) or 0)
    trainer = _Trainer(optimizer)
    assert module.install_optimizer_state_offload(trainer)
    (callback,) = trainer.callbacks
    callback.on_train_end(None, None, None)
    assert calls == [1]
    # Installing again adds no second callback; the kill switch adds none.
    assert module.install_optimizer_state_offload(trainer) and len(trainer.callbacks) == 1
    monkeypatch.setenv("UNSLOTH_OFFLOAD_OPTIMIZER_STATE_UNPIN_AT_END", "0")
    other = _Trainer(optimizer)
    assert module.install_optimizer_state_offload(other) and other.callbacks == []


class _LayerWise(torch.optim.Optimizer):
    def __init__(self, params):
        self.optimizer_dict = {p: torch.optim.SGD([p], lr = 0.1) for p in params}
        super().__init__(params, {"lr": 0.1})


def test_layerwise_optimizers_share_one_budget(monkeypatch):
    module = _module()
    fake = _FakePin()
    monkeypatch.setattr(torch, "empty", fake)
    per = 256 * 4
    monkeypatch.setattr(module, "_pin_budget_bytes", lambda: per)
    meta = [torch.nn.Parameter(torch.zeros(256, device = "meta")) for _ in range(3)]
    offloaders = module.offload_optimizer_state(_LayerWise(meta))
    assert len(offloaders) == 3 and len({id(o.budget) for o in offloaders}) == 1
    # One weight's state fits the cap; the other weights' optimizers see it as used.
    params = [torch.nn.Parameter(torch.zeros(256)) for _ in range(3)]
    budget = module._PinBudget()
    owners = [
        module._StateOffloader(torch.optim.SGD([p], lr = 0.1), pin_budget = budget) for p in params
    ]
    buffers = [o._host_buffer(p, "exp_avg", torch.zeros(256)) for o, p in zip(owners, params)]
    assert [fake.is_pinned(b) for b in buffers] == [True, False, False]
    assert sum(budget.pinned.values()) == per
