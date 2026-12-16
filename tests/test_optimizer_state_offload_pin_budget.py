# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import importlib.util
import os

import pytest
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
    reserve = int(32 * _GIB * 0.15)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "1")
    assert module._pin_budget_bytes() == 20 * _GIB - reserve
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    assert module._pin_budget_bytes() == (20 * _GIB - reserve) // 4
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
    pytest.importorskip("transformers")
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
    params = [torch.nn.Parameter(torch.zeros(256)) for _ in range(3)]
    budget = module._PinBudget()
    owners = [
        module._StateOffloader(torch.optim.SGD([p], lr = 0.1), pin_budget = budget) for p in params
    ]
    buffers = [o._host_buffer(p, "exp_avg", torch.zeros(256)) for o, p in zip(owners, params)]
    assert [fake.is_pinned(b) for b in buffers] == [True, False, False]
    assert sum(budget.pinned.values()) == per


def test_budget_charges_the_rounded_pinned_block(monkeypatch):
    module = _module()
    fake = _FakePin()
    monkeypatch.setattr(torch, "empty", fake)
    offloader, params = _offloader(module, 4, numel = 192)
    # 768 B pins a 1 KiB block: a 3 KiB cap holds three buffers, not four.
    monkeypatch.setattr(module, "_pin_budget_bytes", lambda: 3 * 1024)
    buffers = [offloader._host_buffer(p, "exp_avg", torch.zeros(192)) for p in params]
    assert [fake.is_pinned(b) for b in buffers] == [True, True, True, False]
    assert sum(offloader.pinned.values()) == 3 * 1024
    assert module._pinned_size(0) == 0 and module._pinned_size(1025) == 2048


def _has_cuda():
    try:
        from real_accelerator import has_real_cuda
    except Exception:
        return torch.cuda.is_available()
    return has_real_cuda()


@pytest.mark.skipif(not _has_cuda(), reason = "needs CUDA")
def test_tiled_ranges_leave_no_pin_records_and_release_everything():
    module = _module()
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Embedding(8192, 512), torch.nn.Linear(512, 256)).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr = 1e-3, fused = True)
    offloader = module.offload_optimizer_state(optimizer, chunk_bytes = 4 << 20)
    for _ in range(3):
        x = torch.randint(0, 8192, (8, 64), device = "cuda")
        model(x).float().pow(2).mean().backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none = True)
    assert offloader.tiled_steps > 0
    params = {id(p) for p in model.parameters()}
    assert all(id(p) in params for p, _ in offloader.pinned)
    assert offloader.release_pinned() > 0
    pinned = [
        t
        for st in optimizer.state.values()
        for t in st.values()
        if torch.is_tensor(t) and t.device.type == "cpu" and t.is_pinned()
    ]
    assert pinned == [] and offloader.pinned == {}


def _fake_zoo(monkeypatch, auto):
    # Stands in for unsloth_zoo.gradient_checkpointing: a 4 MiB pinned rounding threshold that is either set by
    # the user at launch (auto = False) or installed by Unsloth Zoo on the first request (auto = True).
    import sys
    import types

    gc = types.ModuleType("unsloth_zoo.gradient_checkpointing")
    gc._GC_PINNED_EXACT_MB = 4
    gc._GC_PINNED_EXACT = False
    gc.threshold = None if auto else 4 << 20

    def enable():
        if auto:
            gc._GC_PINNED_EXACT, gc.threshold = True, 4 << 20
        return gc._GC_PINNED_EXACT

    def block_bytes(nbytes):
        if nbytes <= 0:
            return 0
        if gc.threshold is not None and nbytes > gc.threshold:
            return nbytes
        return 1 << (nbytes - 1).bit_length()

    gc._maybe_enable_exact_pinned = enable
    gc._pinned_block_bytes = block_bytes
    zoo = types.ModuleType("unsloth_zoo")
    zoo.gradient_checkpointing = gc
    monkeypatch.setitem(sys.modules, "unsloth_zoo", zoo)
    monkeypatch.setitem(sys.modules, "unsloth_zoo.gradient_checkpointing", gc)


@pytest.mark.parametrize("auto, n, cap_mib", [(False, 2, 11), (True, 1, 6)])
def test_budget_charges_the_allocator_rounding_policy_in_effect(monkeypatch, auto, n, cap_mib):
    # 5 MiB moments pin 5 MiB blocks above a 4 MiB rounding threshold, not 8 MiB ones. A user-set threshold
    # must be honoured, and Unsloth Zoo's own threshold must be requested before the first budget decision.
    module = _module()
    _fake_zoo(monkeypatch, auto)
    fake = _FakePin()
    monkeypatch.setattr(torch, "empty", fake)
    numel = (5 << 20) // 4
    offloader, params = _offloader(module, n, numel = numel)
    monkeypatch.setattr(module, "_pin_budget_bytes", lambda: cap_mib << 20)
    buffers = [offloader._host_buffer(p, "exp_avg", torch.zeros(numel)) for p in params]
    assert [fake.is_pinned(b) for b in buffers] == [True] * n
    assert offloader.pinned.total == n * (5 << 20)
    assert module._pinned_size(3 << 20) == 4 << 20


def test_tiled_host_buffer_charges_the_allocator_rounding_policy_in_effect(monkeypatch):
    module = _module()
    _fake_zoo(monkeypatch, auto = True)
    fake = _FakePin()
    monkeypatch.setattr(torch, "empty", fake)
    offloader, params = _offloader(module, 1)
    monkeypatch.setattr(module, "_pin_budget_bytes", lambda: 6 << 20)
    buffer = offloader._empty_host((params[0], "exp_avg"), ((5 << 20) // 4,), torch.float32)
    assert fake.is_pinned(buffer) and offloader.pinned.total == 5 << 20
