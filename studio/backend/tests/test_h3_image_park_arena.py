# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MiniMax-H3-Image ``HostParked`` on CPU with pinning stand-ins: packed pinned copies (no per-tensor power-of-two
rounding), each host original repointed at once (never two copies), recasts repacked, the OOM rollback kept."""

from __future__ import annotations

import sys
import weakref
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))


@pytest.fixture(scope = "module")
def h3i():
    pytest.importorskip("torch")
    pytest.importorskip("diffusers")
    pytest.importorskip("transformers")
    from core.inference import diffusion_minimax_h3_image

    return diffusion_minimax_h3_image


def _pow2(n: int) -> int:
    return 1 << max(0, (int(n) - 1).bit_length())


class _Pins:
    """CPU stand-ins: ``pin_memory()`` copies and books torch's power-of-two block; an arena slab (exact registered
    or power-of-two) is a plain uint8 buffer. ``registered=False``: no registered memory (WSL2, ROCm)."""

    def __init__(
        self,
        monkeypatch,
        on_pin = None,
        registered = True,
    ):
        import torch

        from core.inference import diffusion_pinned_arena as arena

        self.per_tensor: list = []  # (payload, reserved) of each per-tensor pin
        self.slabs: list = []  # weakrefs of arena slabs
        self.slab_bytes = 0
        monkeypatch.delenv(arena.PIN_ARENA_ENV, raising = False)

        def pin_memory(t, *args, **kwargs):
            if on_pin is not None:
                on_pin()
            nbytes = t.numel() * t.element_size()
            self.per_tensor.append((nbytes, _pow2(nbytes)))
            return t.clone()

        def alloc(nbytes):
            slab = torch.empty(int(nbytes), dtype = torch.uint8)
            self.slabs.append(weakref.ref(slab))
            self.slab_bytes += int(nbytes)
            return slab

        real_pin = arena.PinnedArena.pin

        def arena_pin(self_, tensor):
            if on_pin is not None:
                on_pin()
            return real_pin(self_, tensor)

        monkeypatch.setattr(torch.Tensor, "pin_memory", pin_memory)
        monkeypatch.setattr(arena, "_alloc_slab", alloc)
        monkeypatch.setattr(
            arena, "_alloc_exact", alloc if registered else (lambda nbytes: None), raising = False
        )
        monkeypatch.setattr(arena.PinnedArena, "pin", arena_pin)

    @property
    def reserved(self) -> int:
        return self.slab_bytes + sum(r for _p, r in self.per_tensor)


def _odd_module():
    """Sizes just past a power of two, as the refiner's and vision tower's bf16 weights are (~1.5x rounding)."""
    import torch

    torch.manual_seed(0)
    m = torch.nn.Sequential(
        torch.nn.Linear(1100, 1000),  # 4.4 MB weight -> 8 MiB block
        torch.nn.Linear(1000, 600),
        torch.nn.LayerNorm(600),
        torch.nn.Linear(600, 1100),
    )
    m.register_buffer("table", torch.randn(300, 7))
    return m


def _snapshot(module):
    return {k: v.detach().clone() for k, v in module.state_dict().items()}


def test_parked_copies_are_packed_not_rounded_per_tensor(h3i, monkeypatch):
    pins = _Pins(monkeypatch)
    m = _odd_module()
    want = _snapshot(m)
    parked = h3i.HostParked(m, "cpu", pin = True)
    payload = parked.bytes
    assert pins.per_tensor == []  # nothing went through torch's per-tensor pinned allocator
    n = len(parked._host)
    assert payload <= pins.reserved <= payload + 512 * n  # one exact slab, alignment only
    assert len(pins.slabs) == 1
    per_tensor = sum(_pow2(t.numel() * t.element_size()) for t in want.values())
    assert per_tensor > payload * 1.3  # what main pinned for the same module
    got = _snapshot(m)
    assert want.keys() == got.keys() and all(torch_equal(want[k], got[k]) for k in want)


def test_without_registered_memory_the_arena_still_beats_per_tensor_rounding(h3i, monkeypatch):
    pins = _Pins(monkeypatch, registered = False)
    m = _odd_module()
    per_tensor = sum(_pow2(t.numel() * t.element_size()) for t in m.state_dict().values())
    parked = h3i.HostParked(m, "cpu", pin = True)
    assert pins.per_tensor == [] and parked.bytes <= pins.reserved < per_tensor


def torch_equal(a, b) -> bool:
    import torch
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)


def test_each_host_original_is_repointed_before_the_next_copy(h3i, monkeypatch):
    """Parking a host-resident module holds at most one original beside the copies made so far, never all of them."""
    import gc

    m = _odd_module()
    originals = [
        weakref.ref(t)
        for owner in m.modules()
        for t in list(owner._parameters.values()) + list(owner._buffers.values())
        if t is not None
    ]
    alive_at_pin: list = []

    def on_pin():
        gc.collect()
        alive_at_pin.append(sum(ref() is not None for ref in originals))

    _Pins(monkeypatch, on_pin = on_pin)
    h3i.HostParked(m, "cpu", pin = True)
    gc.collect()
    n = len(originals)
    assert len(alive_at_pin) == n
    # the k-th copy is made while originals k..n-1 are still attached, and none before k
    assert alive_at_pin == [n - k for k in range(n)]
    assert all(ref() is None for ref in originals)


def test_parking_a_host_module_holds_it_once_plus_one_slab(h3i, monkeypatch):
    """Peak host bytes while parking a host-resident module (the vision tower): live originals + live pinned copies
    stay within the module plus one exact slab, where main held every original beside every pinned block."""
    import gc

    from core.inference import diffusion_pinned_arena as arena

    m = _odd_module()
    tensors = [
        t
        for owner in m.modules()
        for t in list(owner._parameters.values()) + list(owner._buffers.values())
        if t is not None
    ]
    total = sum(t.numel() * t.element_size() for t in tensors)
    biggest = max(t.numel() * t.element_size() for t in tensors)
    originals = [(weakref.ref(t), t.numel() * t.element_size()) for t in tensors]
    del tensors
    peaks: list = []
    pins = None

    def on_pin():
        gc.collect()
        live = sum(n for ref, n in originals if ref() is not None)
        peaks.append(live + (pins.reserved if pins is not None else 0))

    pins = _Pins(monkeypatch, on_pin = on_pin)
    cap = 3 << 20
    monkeypatch.setattr(arena, "EXACT_SLAB_BYTES", cap, raising = False)
    h3i.HostParked(m, "cpu", pin = True)
    on_pin()
    assert max(peaks) <= total + max(cap, biggest) + 512 * len(originals)
    assert pins.reserved <= total + 512 * len(originals)


def test_exact_slabs_cut_in_order_with_nothing_left_over():
    from core.inference.diffusion_pinned_arena import exact_slabs

    assert exact_slabs([100, 0, 300], cap = 4096) == [512 + 300]
    assert exact_slabs([3000, 3000, 10_000, 5], cap = 4096) == [3000, 3000, 10_000, 5]
    assert exact_slabs([1000, 1000, 1000], cap = 2048) == [1024 + 1000, 1000]


def test_pageable_parking_also_repoints_each_original_at_once(h3i, monkeypatch):
    import gc

    import torch

    m = _odd_module()
    originals = [
        weakref.ref(t)
        for owner in m.modules()
        for t in list(owner._parameters.values()) + list(owner._buffers.values())
        if t is not None
    ]
    alive: list = []
    real_detach = torch.Tensor.detach

    def detach(t, *a, **k):
        gc.collect()
        alive.append(sum(ref() is not None for ref in originals))
        return real_detach(t, *a, **k)

    monkeypatch.setattr(torch.Tensor, "detach", detach)
    h3i.HostParked(m, "cpu", pin = False)
    monkeypatch.undo()
    n = len(originals)
    assert alive[:n] == [n - k for k in range(n)]


def test_arena_off_keeps_the_per_tensor_pin(h3i, monkeypatch):
    from core.inference import diffusion_pinned_arena as arena

    pins = _Pins(monkeypatch)
    monkeypatch.setenv(arena.PIN_ARENA_ENV, "0")
    m = _odd_module()
    want = _snapshot(m)
    h3i.HostParked(m, "cpu", pin = True)
    assert pins.slab_bytes == 0 and len(pins.per_tensor) == len(want)
    got = _snapshot(m)
    assert all(torch_equal(want[k], got[k]) for k in want)


def test_pin_false_never_pins(h3i, monkeypatch):
    pins = _Pins(monkeypatch)
    m = _odd_module()
    want = _snapshot(m)
    parked = h3i.HostParked(m, "cpu", pin = False)
    assert pins.reserved == 0 and parked.bytes == sum(
        t.numel() * t.element_size() for t in want.values()
    )
    got = _snapshot(m)
    assert all(torch_equal(want[k], got[k]) for k in want)


def test_a_recast_phase_repacks_and_frees_the_old_slabs(h3i, monkeypatch):
    """The VAE canvas's fp32 fallback recasts the decoder in its phase: the recast copies are packed and the old
    slabs go, rather than staying alive behind the tensors the phase kept."""
    import gc

    import torch

    pins = _Pins(monkeypatch)
    m = _odd_module().half()
    parked = h3i.HostParked(m, "cpu", pin = True)
    first = list(pins.slabs)
    assert first and pins.per_tensor == []
    parked.enter()
    m[0].float()  # part of the module only, as set_decoder_dtype casts the decoder
    m.register_buffer("extra", torch.ones(5))  # a tensor the phase adds
    parked.leave()
    gc.collect()
    assert all(ref() is None for ref in first)  # no old slab outlives the recast
    assert pins.per_tensor == []
    assert m[0].weight.dtype == torch.float32 and m[1].weight.dtype == torch.float16
    assert parked.bytes == sum(t.numel() * t.element_size() for t in m.state_dict().values())
    assert len(pins.slabs) == len(first) + 1  # the repack is one exact slab
    # the next phase brings the recast weights, not the snapshot
    parked.enter()
    assert m[0].weight.dtype == torch.float32 and torch.equal(m.extra, torch.ones(5))
    parked.leave()


def test_an_unchanged_phase_keeps_the_same_host_copies(h3i, monkeypatch):
    pins = _Pins(monkeypatch)
    m = _odd_module()
    parked = h3i.HostParked(m, "cpu", pin = True)
    ptrs = [host.data_ptr() for *_k, host in parked._host]
    slabs = pins.slab_bytes
    for _ in range(3):
        parked.enter()
        parked.enter()
        parked.leave()
        assert parked.depth == 1
        parked.leave()
    assert [host.data_ptr() for *_k, host in parked._host] == ptrs and pins.slab_bytes == slabs


def test_the_oom_rollback_puts_the_packed_copies_back(h3i, monkeypatch):
    import torch

    _Pins(monkeypatch)
    m = _odd_module()
    parked = h3i.HostParked(m, "meta", pin = True)
    ptrs = [host.data_ptr() for *_k, host in parked._host]
    real_to = torch.Tensor.to
    calls = []

    def to(self, *args, **kwargs):
        if args and str(args[0]) == "meta":
            calls.append(1)
            if len(calls) == 3:
                raise torch.cuda.OutOfMemoryError("injected")
        return real_to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", to)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        parked.enter()
    assert parked.depth == 0
    assert all(p.device.type == "cpu" for p in m.parameters())
    assert [p.data_ptr() for p in m.state_dict().values()] == ptrs


def test_a_plain_subclass_keeps_its_own_pin(h3i, monkeypatch):
    import torch

    class Tagged(torch.Tensor):
        pass

    pins = _Pins(monkeypatch)
    m = torch.nn.Linear(300, 300)
    m.register_buffer("tag", torch.randn(64).as_subclass(Tagged))
    h3i.HostParked(m, "cpu", pin = True)
    assert type(m.tag) is Tagged
    assert [p for p, _r in pins.per_tensor] == [64 * 4]  # the subclass alone took pin_memory()


def test_a_refused_slab_falls_back_to_the_per_tensor_pin(h3i, monkeypatch):
    from core.inference import diffusion_pinned_arena as arena

    pins = _Pins(monkeypatch)

    def refuse(nbytes):
        raise RuntimeError("injected: no pinned slab")

    monkeypatch.setattr(arena, "_alloc_slab", refuse)
    monkeypatch.setattr(arena, "_alloc_exact", refuse, raising = False)
    tried = []
    real_take = arena.PinnedArena._take
    monkeypatch.setattr(
        arena.PinnedArena, "_take", lambda self, n: tried.append(n) or real_take(self, n)
    )
    m = _odd_module()
    want = _snapshot(m)
    h3i.HostParked(m, "cpu", pin = True)
    assert len(pins.per_tensor) == len(want)
    assert len(tried) == 1  # one refusal turns the arena off for the rest of the park
    got = _snapshot(m)
    assert all(torch_equal(want[k], got[k]) for k in want)
