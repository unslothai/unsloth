# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""An image model that replaces another takes over its page-locked slabs instead of locking new ones."""

import gc
import sys
import types

import pytest
import torch as real_torch
from core.inference import diffusion_memory as dm
from core.inference import diffusion_pinned_arena as arena_mod
from core.inference.llama_cpp import LlamaCppBackend

from .test_diffusion_backend import (  # noqa: F401 - fixture
    _FakePipeline,
    _loaded_backend,
    _load_into,
    fake_runtime,
)

SLAB = 1 << 16


@pytest.fixture
def driver(monkeypatch):
    calls = types.SimpleNamespace(
        locked = [], unlocked = [], zeroed = [], free_mib = 40 << 10, total_mib = 64 << 10
    )

    class Cudart:
        def cudaHostRegister(self, ptr, size, flags):
            calls.locked.append(size)
            return 0

        def cudaHostUnregister(self, ptr):
            calls.unlocked.append(ptr)
            return 0

    real_zero = real_torch.Tensor.zero_
    monkeypatch.setattr(
        real_torch.Tensor, "zero_", lambda t: (calls.zeroed.append(t.numel()), real_zero(t))[1]
    )
    monkeypatch.delenv("UNSLOTH_DIFFUSION_SLAB_HANDOVER", raising = False)
    monkeypatch.delenv(dm.REGISTERED_SLAB_ENV, raising = False)
    monkeypatch.setattr(dm, "_fast_pin_supported", lambda device = None: True)
    monkeypatch.setattr(dm, "_SPARE_MIN_BYTES", SLAB, raising = False)
    monkeypatch.setattr(
        LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: calls.free_mib)
    )
    monkeypatch.setattr(dm, "_host_ram_capacity_mib", lambda: calls.total_mib)
    monkeypatch.setattr(dm, "consume_cuda_error", lambda: None, raising = False)
    # the tests of a load swap in a torch without these
    for name in ("from_numpy", "uint8"):
        monkeypatch.setattr(sys.modules["torch"], name, getattr(real_torch, name), raising = False)
    cuda = sys.modules["torch"].cuda
    monkeypatch.setattr(cuda, "cudart", Cudart, raising = False)
    monkeypatch.setattr(cuda, "synchronize", lambda device = None: None, raising = False)
    monkeypatch.setattr(cuda, "current_device", lambda: 0, raising = False)
    monkeypatch.setattr(dm, "_REGISTERED_HOST_BYTES", {})
    yield calls
    gc.collect()
    assert not getattr(dm, "_SPARE_SLABS", None)


@pytest.fixture
def two_loads(fake_runtime, driver, monkeypatch, tmp_path):  # noqa: F811
    """Two loads through ``load_pipeline``; each pipeline page-locks its weights in slabs, in a reference cycle."""
    sizes = [[SLAB] * 6, [SLAB] * 5]
    built = []

    def from_pretrained(cls, base, **kwargs):
        pipe = original(cls, base, **kwargs)
        weights = [
            real_torch.full((n,), len(built) + 1, dtype = real_torch.uint8) for n in sizes[len(built)]
        ]
        arena = arena_mod.PinnedArena(slab_bytes = SLAB)
        pipe.weights = []
        for w in weights:
            room = arena.empty(w.numel())
            room.copy_(w)
            pipe.weights.append(room)
        pipe.myself = pipe
        built.append(len(driver.locked))
        return pipe

    original = _FakePipeline.from_pretrained.__func__
    monkeypatch.setattr(_FakePipeline, "from_pretrained", classmethod(from_pretrained))
    monkeypatch.setattr("core.inference.diffusion.clear_gpu_cache", gc.collect)

    def run():
        backend = _loaded_backend(tmp_path)
        _load_into(backend, tmp_path)
        return backend

    return run


def test_the_next_model_takes_the_slabs_over(two_loads, driver):
    backend = two_loads()
    assert len(driver.locked) == 6, "the second model page-locked slabs of its own"
    assert len(driver.unlocked) == 1, "the slab nobody took goes back when the load ends"
    assert len(driver.zeroed) == 6
    assert all(bool((w == 2).all()) for w in backend._state.pipe.weights)
    backend.unload()
    gc.collect()
    assert len(driver.unlocked) == 6 and not dm._REGISTERED_HOST_BYTES


@pytest.mark.parametrize("why", ["switched off", "23 GiB free"])
def test_every_slab_goes_back_first_without_room_or_when_off(two_loads, driver, monkeypatch, why):
    if why == "switched off":
        monkeypatch.setenv("UNSLOTH_DIFFUSION_SLAB_HANDOVER", "0")
    else:
        driver.free_mib = 23 << 10
    two_loads()
    assert len(driver.locked) == 11 and len(driver.unlocked) == 6


def test_a_failed_load_keeps_nothing(two_loads, driver, monkeypatch, tmp_path):
    backend = _loaded_backend(tmp_path)

    def broken(cls, base, **kwargs):
        raise RuntimeError("no such file")

    monkeypatch.setattr(_FakePipeline, "from_pretrained", classmethod(broken))
    with pytest.raises(Exception, match = "no such file"):
        _load_into(backend, tmp_path)
    assert len(driver.unlocked) == 6 and not dm._REGISTERED_HOST_BYTES


def test_unload_alone_keeps_nothing(two_loads, driver, tmp_path):
    _loaded_backend(tmp_path).unload()
    gc.collect()
    assert len(driver.unlocked) == 6


def _waiting(monkeypatch, mib):
    monkeypatch.setattr(dm, "_SPARE_SLABS", [types.SimpleNamespace(_size = mib << 20)])


def test_waiting_slabs_count_as_free_ram_once(driver, monkeypatch):
    from core.inference.diffusion_small_host import host_ram_mib

    monkeypatch.setattr(dm, "_is_wsl2_nvidia", lambda: False)
    monkeypatch.setattr(sys, "platform", "linux")
    plan = types.SimpleNamespace(estimates = {"replaced_ram_mib": 5000})

    def readings():
        return (
            dm._available_system_memory_mib(),
            dm._allocatable_host_memory_mib(),
            host_ram_mib()[1],
            dm._pin_budget_mib(),
            dm._linux_ram_for_download_mib(plan),
        )

    for limit in (None, 60 << 10):
        monkeypatch.setattr(dm, "_cgroup_memory_limit_mib", lambda: limit)
        monkeypatch.setattr(dm, "_system_memory_mib", lambda: (64 << 10, driver.free_mib))
        monkeypatch.setattr(
            "utils.host_memory.credited_cgroup_headroom_mib", lambda: driver.free_mib
        )
        driver.free_mib = 40 << 10
        dm._SPARE_SLABS.clear()
        given_back = readings()
        driver.free_mib -= 3072
        _waiting(monkeypatch, 3072)
        # the replaced RAM of the last one has the waiting slabs already
        assert readings() == (*given_back[:4], given_back[4] - 3072)
        assert dm._SPARE_SLABS
    dm._SPARE_SLABS.clear()


def test_waiting_slabs_go_back_when_ram_runs_low(driver, monkeypatch):
    driver.free_mib = 23 << 10
    _waiting(monkeypatch, 3072)
    assert dm._available_system_memory_mib() == (26 << 10)
    assert not dm._SPARE_SLABS


def test_a_tenth_of_the_ram_waits_at_most(two_loads, driver):
    driver.total_mib = 2  # room for three slabs
    two_loads()
    assert len(driver.locked) == 6 + 2


def test_only_an_equal_slab_of_the_same_card_is_taken(driver):
    with dm.slab_handover(None):
        slab = dm.registered_pinned_empty(SLAB)
        ptr = slab.data_ptr()
        small = dm.registered_pinned_empty(SLAB // 2)
        with dm.keep_slabs(True, None):
            del slab, small
        assert len(dm._SPARE_SLABS) == 1 and len(driver.unlocked) == 1
        other = dm.registered_pinned_empty(SLAB * 2)
        dm._SPARE_SLABS[0]._device = 1
        elsewhere = dm.registered_pinned_empty(SLAB)
        assert elsewhere.data_ptr() != ptr
        dm._SPARE_SLABS[0]._device = 0
        filled = dm.registered_pinned_empty(SLAB, fill = lambda b: b.fill_(9))
        assert filled.data_ptr() == ptr and bool((filled == 9).all())
        assert len(driver.locked) == 4
    del other, elsewhere, filled
