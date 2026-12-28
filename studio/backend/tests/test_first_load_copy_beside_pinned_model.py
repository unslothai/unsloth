# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A first INT8 load on Windows: the copy being saved does not hold the model a second time, a refused page-lock is no
failed picture, and a full PC is not reported as a full graphics card."""

from __future__ import annotations

import gc
import sys
import threading
import types
import weakref

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchao")
pytest.importorskip("safetensors")

import test_diffusion_prequant_cache as T
import test_diffusion_prequant_cache_async as A
from core.inference import diffusion_batched as batched
from core.inference import diffusion_fast_load as fast_load
from core.inference import diffusion_lora_fuse as fuse
from core.inference import diffusion_memory as dm
from core.inference import diffusion_offload_prefetch as prefetch
from core.inference import diffusion_pinned_arena as arena_mod
from core.inference import diffusion_prequant_cache as C

env = A.env
REFUSED = "CUDA error: resource already mapped\nReturning 208 (CUDA_ERROR_ALREADY_MAPPED) from cuMemHostAlloc"


def _page_lock(
    model,
    monkeypatch,
    slab = lambda n: torch.empty(n, dtype = torch.uint8),
) -> None:
    """What group offloading does with every weight, without a card."""
    monkeypatch.setattr(arena_mod, "_alloc_slab", slab)
    arena = arena_mod.PinnedArena(slab_bytes = 1 << 20)
    for t in [*model.parameters(), *model.buffers()]:
        arena_mod._repoint(t, arena.pin(t))


@pytest.mark.parametrize("running", [False, True])
def test_the_write_takes_the_page_locked_copy_and_frees_its_own(
    env, tmp_path, monkeypatch, running
):
    base, model, twin = A._two_builds(tmp_path, "int8")
    ref = A._sync_reference(tmp_path, monkeypatch, base, twin)
    monkeypatch.setenv(C.ENV_DIR, str(env))
    pending = C.save_runtime_quant(model, T._fam(base), base_repo = str(base), defer = True)
    assert isinstance(pending, C.PendingWrite)
    held = [weakref.ref(t.untyped_storage()) for t in pending._job.flat.values()]
    with monkeypatch.context() as patch:
        patch.setattr(sys, "platform", "win32")
        if running:
            patch.setattr(pending, "_thread", types.SimpleNamespace())
        _page_lock(model, patch)
    gc.collect()
    locked = {
        leaf.untyped_storage().data_ptr()
        for t in [*model.parameters(), *model.buffers()]
        for leaf in arena_mod._plain_leaves(t)
    }
    assert {t.untyped_storage().data_ptr() for t in pending._job.flat.values()} <= locked
    assert held and not any(r() is not None and r().data_ptr() not in locked for r in held)
    assert pending.start() and pending.wait(60.0)
    assert A._sha(pending.result) == A._sha(ref)


class _Finished(threading.Event):
    """Notes what the write still holds at the moment an unload that waits for it goes on."""

    def __init__(self, slabs):
        super().__init__()
        self.slabs, self.alive = slabs, None

    def set(self):
        gc.collect()
        self.alive = [ref() is not None for ref in self.slabs]
        super().set()


@pytest.mark.parametrize("cancelled", [False, True])
def test_an_unload_during_the_write_leaves_a_whole_file_or_none_and_no_locked_memory(
    env, tmp_path, monkeypatch, cancelled
):
    np = pytest.importorskip("numpy")
    base, model, twin = A._two_builds(tmp_path, "int8")
    ref = A._sync_reference(tmp_path, monkeypatch, base, twin)
    monkeypatch.setenv(C.ENV_DIR, str(env))
    pending = C.save_runtime_quant(model, T._fam(base), base_repo = str(base), defer = True)
    slabs = []

    def slab(nbytes):
        room = np.zeros(nbytes, dtype = np.uint8)
        slabs.append(weakref.ref(room))
        return torch.from_numpy(room)

    with monkeypatch.context() as patch:
        patch.setattr(sys, "platform", "win32")
        _page_lock(model, patch, slab)
    pending._finished = _Finished(slabs)
    writing, unloading = threading.Event(), threading.Event()
    real = C.write_streaming_safetensors

    def held_up(
        path,
        tensors,
        metadata = None,
        cancel_check = None,
        **kwargs,
    ):
        def check():
            writing.set()
            assert unloading.wait(30.0)
            if cancel_check is not None:
                cancel_check()

        return real(path, tensors, metadata, cancel_check = check, **kwargs)

    monkeypatch.setattr(C, "write_streaming_safetensors", held_up)
    assert pending.start() and writing.wait(30.0)
    del model  # what an unload does
    gc.collect()
    assert slabs and any(ref() is not None for ref in slabs)
    if cancelled:
        pending.cancel()
    unloading.set()
    assert (C.cancel_background_writes if cancelled else C.finish_background_writes)(30.0)
    assert pending._finished.alive == [False] * len(slabs)
    if cancelled:
        assert pending.result is None and A._leftovers(env) == []
        assert C.lookup(T._fam(base), "int8", base_repo = str(base)) is None
    else:
        assert A._sha(pending.result) == A._sha(ref)


def test_page_locking_an_unrelated_tensor_leaves_the_write_alone(env, tmp_path, monkeypatch):
    base, model = T._write_base(tmp_path)
    T._quantize(model, "int8")
    pending = C.save_runtime_quant(model, T._fam(base), base_repo = str(base), defer = True)
    before = dict(pending._job.flat)
    monkeypatch.setattr(sys, "platform", "win32")
    name, t = next((n, t) for n, t in before.items() if t.dim() == 2 and t.numel() > 1)
    C.adopt_pinned(torch.zeros_like(t), torch.zeros_like(t))
    C.adopt_pinned(t, torch.zeros(1))  # another shape at the same address
    assert all(pending._job.flat[n] is before[n] for n in before), name
    pending.discard()


def test_windows_counts_what_it_can_still_promise(monkeypatch):
    monkeypatch.setattr(dm, "_system_memory_mib", lambda: (128 << 10, 90 << 10))
    monkeypatch.setattr(C, "_cgroup_memory_bytes", lambda: (None, None))
    monkeypatch.setattr(fast_load, "_commit_room_mib", lambda: 20 << 10)
    assert C._host_memory_bytes() == (128 << 30, 90 << 30) or sys.platform == "win32"
    monkeypatch.setattr(sys, "platform", "win32")
    assert C._host_memory_bytes() == (128 << 30, 20 << 30)
    monkeypatch.setattr(fast_load, "_commit_room_mib", lambda: None)
    assert C._host_memory_bytes() == (128 << 30, 90 << 30)


class _Weight:
    def __init__(self, message):
        self.message = message

    def is_pinned(self):
        return False

    def pin_memory(self):
        raise RuntimeError(self.message)


@pytest.mark.parametrize(
    "message", [REFUSED, "CUDA error: out of memory", "HIP error: out of memory"]
)
def test_a_refused_page_lock_copies_from_ordinary_memory(monkeypatch, message):
    monkeypatch.setattr(dm, "_is_wsl2", lambda: False)
    weight = _Weight(message)
    assert prefetch._pin_or_pageable(weight) is weight


def test_any_other_error_of_a_page_lock_still_shows(monkeypatch):
    monkeypatch.setattr(dm, "_is_wsl2", lambda: False)
    with pytest.raises(RuntimeError, match = "launch failure"):
        prefetch._pin_or_pageable(_Weight("CUDA error: unspecified launch failure"))


@pytest.mark.parametrize(
    "message, refused", [(REFUSED, True), ("CUDA error: launch failure", False)]
)
def test_a_refused_page_lock_inside_a_render_does_not_end_it(monkeypatch, message, refused):
    from core.inference import diffusion_int8_attention as attention
    from core.inference import diffusion_tp2 as tp2
    from core.inference import video_minimax_h3_residency as residency

    real = torch.empty

    def empty(
        *args,
        pin_memory = False,
        **kwargs,
    ):
        if pin_memory:
            raise RuntimeError(message)
        return real(*args, **kwargs)

    monkeypatch.setattr(dm, "_is_wsl2", lambda: False)
    monkeypatch.setattr(torch, "empty", empty)
    monkeypatch.setattr(torch.cuda, "Event", lambda: types.SimpleNamespace(record = lambda: None))
    counts = torch.arange(3, dtype = torch.int32)
    plan = {
        "sinks": None,
        "off": {"rcnt": 0},
        "layout": {"rcnt": (None, (3,))},
        "checks": [],
    }
    swap = object.__new__(tp2.HostSwap)
    swap.devices, swap.pin = [torch.device("cpu")] * 2, True
    swap._host, swap._tmp = tp2.OrderedDict(), tp2.OrderedDict()
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda _t: _Weight(message).pin_memory())
    monkeypatch.setattr(residency, "_registers_host", lambda: False)
    weight = torch.ones(4)
    runs = [
        lambda: attention._check_sinks(plan, counts.view(torch.uint8), 0),
        lambda: swap._bufs(4, torch.float32),
        lambda: residency._pin_host_tensor(weight),
    ]
    if not refused:
        for run in runs:
            with pytest.raises(RuntimeError, match = "launch failure"):
                run()
        return
    for run in runs[:2]:
        run()
    assert torch.equal(plan["checks"][0][1], counts)
    assert [t.numel() for t in swap._host[(4, torch.float32)]] == [4, 4]
    assert runs[2]() is weight


def test_group_offloading_keeps_a_weight_that_cannot_be_page_locked(monkeypatch):
    go = pytest.importorskip("diffusers.hooks.group_offloading")
    if not hasattr(go.ModuleGroup, "_to_cpu"):
        pytest.skip(
            reason = "diffusers 0.36 has no ModuleGroup._to_cpu: its copy goes through _pin_or_pageable, tested above"
        )
    asked = []

    def stock(tensor, low_cpu_mem_usage):
        asked.append(low_cpu_mem_usage)
        if not low_cpu_mem_usage:
            raise RuntimeError(REFUSED)
        return tensor

    def refuse(nbytes):
        raise RuntimeError(REFUSED)

    monkeypatch.setattr(dm, "_is_wsl2", lambda: False)
    monkeypatch.setattr(go.ModuleGroup, "_to_cpu", staticmethod(stock))
    monkeypatch.setattr(arena_mod, "_alloc_slab", refuse)
    weight = torch.ones(8)
    with arena_mod.pinned_arena_for_group_offload(enabled = True):
        assert go.ModuleGroup._to_cpu(weight, False) is weight
    assert asked == [False, True]


OOM = (
    "CUDA error: out of memory\nSearch for `cudaErrorMemoryAllocation' in https://docs.nvidia.com/"
)


@pytest.mark.parametrize(
    "exc, platform, room, pc",
    [
        (RuntimeError(REFUSED), "win32", 40_000, True),
        (MemoryError(), "win32", 40_000, True),
        (MemoryError(), "linux", None, True),
        (RuntimeError(OOM), "win32", 700, True),
        # what the driver answered on an RTX 5090 PC with 0 to 1.9 GB left to promise
        (
            RuntimeError("CUDA error: unknown error\nSearch for `cudaErrorUnknown'"),
            "win32",
            50,
            True,
        ),
        (RuntimeError("CUDA error: resource already mapped"), "win32", 1900, True),
        (RuntimeError(OOM), "win32", 40_000, False),
        (RuntimeError(OOM), "win32", None, False),
        (RuntimeError(OOM), "linux", None, False),
    ],
)
def test_the_error_names_the_memory_that_ran_out(monkeypatch, exc, platform, room, pc):
    from core.inference.video import video_failure_detail
    from routes.inference import _generate_failure_detail

    monkeypatch.setattr(fast_load, "_commit_room_mib", lambda: room)
    monkeypatch.setattr(sys, "platform", platform)
    texts = _generate_failure_detail(exc), video_failure_detail(exc)
    monkeypatch.undo()
    assert [batched.HOST_MEMORY_DETAIL in t for t in texts] == [pc, pc]
    assert [("smaller" in t) for t in texts] == [not pc, not pc]


def test_an_unknown_driver_error_with_memory_left_is_not_called_a_full_pc(monkeypatch):
    monkeypatch.setattr(fast_load, "_commit_room_mib", lambda: 40_000)
    monkeypatch.setattr(sys, "platform", "win32")
    assert not batched.ran_out_of_host_memory(RuntimeError("CUDA error: unknown error"))


def test_folding_a_lora_into_the_weights_ends_a_write_that_reads_them(env, tmp_path):
    peft = pytest.importorskip("peft")
    base, model = T._write_base(tmp_path)
    T._quantize(model, "int8")
    pending = C.save_runtime_quant(model, T._fam(base), base_repo = str(base), defer = True)
    dit = peft.get_peft_model(
        torch.nn.Sequential(torch.nn.Linear(8, 8)), peft.LoraConfig(target_modules = ["0"], r = 2)
    )
    assert fuse.fuse(types.SimpleNamespace(), [dit])
    assert pending.done() and pending.result is None
