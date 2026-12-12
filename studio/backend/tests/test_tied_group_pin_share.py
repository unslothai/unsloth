# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A Parameter tied across two offload groups (UMT5's shared embedding) is pinned once in the background (CPU)."""

import gc
import types

import pytest

torch = pytest.importorskip("torch")

import core.inference.diffusion_memory as mem
import core.inference.diffusion_pinned_arena as arena_mod

_ENV = "UNSLOTH_DIFFUSION_SHARE_TIED_PINS"


class _Pins:
    """Counts the copies each pin path makes; a copy is a clone standing in for the pinned tensor."""

    def __init__(
        self,
        monkeypatch,
        refuse = False,
    ):
        self.calls = 0
        self.bytes = 0
        self.registered = 0
        self.slabs = 0
        pins = self

        def _pin_memory(t, *a, **k):
            pins.calls += 1
            pins.bytes += t.numel() * t.element_size()
            return t.clone()

        def _registered(src, device = None):
            if refuse:
                raise RuntimeError("cudaHostRegister refused")
            pins.registered += 1
            pins.bytes += src.numel() * src.element_size()
            return src.clone()

        def _alloc_slab(nbytes):
            pins.slabs += nbytes
            return torch.empty(nbytes, dtype = torch.uint8)

        monkeypatch.setattr(torch.Tensor, "pin_memory", _pin_memory)
        monkeypatch.setattr(mem, "_registered_pin", _registered)
        monkeypatch.setattr(arena_mod, "_alloc_slab", _alloc_slab)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(torch.cuda, "set_device", lambda *a, **k: None)


def _groups(snapshot = False):
    """UMT5 under leaf offload: ``shared`` and ``encoder.embed_tokens`` are two modules with one weight, so two
    groups each hold their own ``param.data.cpu()`` view of the same host storage."""
    torch.manual_seed(0)
    emb = torch.nn.Parameter(torch.randn(512, 256).to(torch.bfloat16), requires_grad = False)
    lin = torch.nn.Parameter(torch.randn(256, 256).to(torch.bfloat16), requires_grad = False)
    other = emb.data.clone() if snapshot else emb.data
    a = types.SimpleNamespace(cpu_param_dict = {emb: emb.data})
    b = types.SimpleNamespace(cpu_param_dict = {emb: other, lin: lin.data})
    return [a, b], emb, lin


def _run(
    monkeypatch,
    platform = "linux",
    fast = False,
    env = None,
    snapshot = False,
    refuse = False,
):
    monkeypatch.setattr(mem.sys, "platform", platform)
    monkeypatch.delenv("UNSLOTH_DIFFUSION_BACKGROUND_PIN_SLABS", raising = False)
    monkeypatch.delenv(_ENV, raising = False)
    if env is not None:
        monkeypatch.setenv(_ENV, env)
    monkeypatch.setattr(mem, "_bump_placement_epoch", lambda: None)
    pins = _Pins(monkeypatch, refuse = refuse)
    groups, emb, lin = _groups(snapshot)
    before = {"emb": emb.detach().clone(), "lin": lin.detach().clone()}
    pinner = mem._GroupPinner(types.SimpleNamespace(), groups, torch.device("cpu"), None, fast = fast)
    pinner._run()
    return pins, groups, emb, lin, before, pinner


def _nbytes(t):
    return t.numel() * t.element_size()


@pytest.mark.parametrize("platform,fast", [("linux", False), ("linux", True), ("win32", False)])
def test_a_tied_weight_in_two_groups_is_copied_once(monkeypatch, platform, fast):
    pins, (a, b), emb, lin, before, pinner = _run(monkeypatch, platform = platform, fast = fast)
    assert a.cpu_param_dict[emb] is b.cpu_param_dict[emb]
    assert pins.bytes == _nbytes(emb) + _nbytes(lin) or pins.slabs, pins.bytes
    # the cap and the log keep charging both owners; the shared part is reported on its own
    assert pinner.pinned == 2 * _nbytes(emb) + _nbytes(lin)
    assert pinner.shared_bytes == _nbytes(emb)
    assert torch.equal(a.cpu_param_dict[emb], before["emb"])
    assert torch.equal(b.cpu_param_dict[lin], before["lin"])
    assert torch.equal(emb.detach(), before["emb"])


def test_windows_slabs_shrink_by_the_shared_copy(monkeypatch):
    shared, *_ = _run(monkeypatch, platform = "win32")
    dup, *_ = _run(monkeypatch, platform = "win32", env = "0")
    assert shared.slabs < dup.slabs, (shared.slabs, dup.slabs)


def test_freeing_one_owner_leaves_the_other_with_its_pinned_copy(monkeypatch):
    _pins, (a, b), emb, _lin, before, _p = _run(monkeypatch)
    held = b.cpu_param_dict[emb]
    a.cpu_param_dict.clear()
    del a
    gc.collect()
    assert b.cpu_param_dict[emb] is held
    assert torch.equal(held, before["emb"])
    assert torch.equal(emb.detach(), before["emb"])


def test_a_separate_snapshot_pins_its_own_copy(monkeypatch):
    pins, (a, b), emb, lin, before, pinner = _run(monkeypatch, snapshot = True)
    assert a.cpu_param_dict[emb] is not b.cpu_param_dict[emb]
    assert pins.calls == 3 and pinner.shared_bytes == 0
    assert torch.equal(b.cpu_param_dict[emb], before["emb"])


def test_the_kill_switch_pins_each_group_again(monkeypatch):
    pins, (a, b), emb, _lin, before, pinner = _run(monkeypatch, env = "0")
    assert a.cpu_param_dict[emb] is not b.cpu_param_dict[emb]
    assert pins.calls == 3 and pinner.shared_bytes == 0
    assert torch.equal(b.cpu_param_dict[emb], before["emb"])


def test_a_refused_registration_falls_back_per_group_without_failing(monkeypatch):
    pins, (a, b), emb, lin, before, pinner = _run(monkeypatch, fast = True, refuse = True)
    # each group falls back to the allocator pin of its own view, as before
    assert pins.calls == 3
    assert torch.equal(a.cpu_param_dict[emb], before["emb"])
    assert torch.equal(b.cpu_param_dict[emb], before["emb"])
    assert torch.equal(b.cpu_param_dict[lin], before["lin"])
    assert pinner.pinned == 2 * _nbytes(emb) + _nbytes(lin)
