# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""empty_cache from one card must wait for the other cards' queued work (expandable segments unmap their freed
segments at once); a run on one card gets no added sync. Fake torch: every call is recorded in order."""

from __future__ import annotations

import contextlib
import inspect
import sys
import types

import pytest

from core.inference import diffusion_cuda_graph as cg
from core.inference import diffusion_memory as dm
from core.inference import diffusion_multigpu as mg
from core.inference import diffusion_layer_split_plan as lsp
from core.inference import diffusion_tp2 as tp2
from core.inference.diffusion_memory import DeviceMemory


def _fake_torch(
    monkeypatch,
    reserved,
    current = 0,
    initialized = True,
):
    """``reserved[i]`` = bytes the caching allocator holds on card i; ``calls`` records syncs and empty_cache."""
    calls = []

    def current_device():
        calls.append(("current_device",))
        return current

    def synchronize(device = None):
        calls.append(("sync", current if device is None else int(getattr(device, "index", device))))

    cuda = types.SimpleNamespace(
        is_available = lambda: True,
        is_initialized = lambda: initialized,
        device_count = lambda: len(reserved),
        current_device = current_device,
        memory_reserved = lambda index: reserved[index],
        synchronize = synchronize,
        empty_cache = lambda: calls.append(("empty",)),
        is_current_stream_capturing = lambda: False,
        device = lambda d: contextlib.nullcontext(),
    )
    torch = types.ModuleType("torch")
    torch.cuda = cuda
    torch._C = types.SimpleNamespace()
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.delenv(SYNC_ENV, raising = False)
    return calls


SYNC_ENV = "UNSLOTH_MULTIGPU_EMPTY_CACHE_SYNC"


def _synced_count():
    return getattr(cg, "_OTHER_CARD_SYNCS", [0])[0]


def _syncs(calls):
    return [c[1] for c in calls if c[0] == "sync"]


def _flush(calls):
    assert cg._flush_retired_locked(cg._RETIRED_POOLS[0]) is True
    return calls


def _settle(calls, monkeypatch):
    snap = DeviceMemory("cuda", "cuda", "discrete_vram", free_mib = 170_000, total_mib = 183_359)
    monkeypatch.setattr(dm, "snapshot_device_memory", lambda target: snap)
    target = types.SimpleNamespace(device = "cuda", device_name = "cuda", memory_kind = "discrete_vram")
    dm.settled_snapshot_device_memory(target, attempts = 1, delay_s = 0)
    return calls


def _router_clear(calls):
    mg._empty_cache_synced()
    return calls


ENTRIES = {
    "cuda_graph_flush": lambda calls, mp: _flush(calls),
    "settled_snapshot": _settle,
    "multigpu_clear": lambda calls, mp: _router_clear(calls),
}


@pytest.mark.parametrize("entry", sorted(ENTRIES))
def test_other_cards_holding_memory_are_synced_before_empty_cache(monkeypatch, entry):
    # Four cards, cuda:1 current; cuda:2 holds nothing. cuda:0 and cuda:3 must finish before the cache is emptied.
    calls = _fake_torch(monkeypatch, reserved = [4 << 20, 8 << 20, 0, 2 << 20], current = 1)
    ENTRIES[entry](calls, monkeypatch)
    empty_at = calls.index(("empty",))
    others = [c[1] for c in calls[:empty_at] if c[0] == "sync" and c[1] != 1]
    assert others == [0, 3]
    assert ("sync", 2) not in calls


@pytest.mark.parametrize("entry", sorted(ENTRIES))
@pytest.mark.parametrize("reserved", [[8 << 20], [8 << 20, 0], [0, 0]])
def test_one_card_in_use_adds_no_sync(monkeypatch, entry, reserved):
    # A one-card host, or a multi-card host where only the current card holds memory: the syncs main ran, no more.
    calls = _fake_torch(monkeypatch, reserved = reserved, current = 0)
    before = _synced_count()
    ENTRIES[entry](calls, monkeypatch)
    assert ("empty",) in calls
    assert all(card == 0 for card in _syncs(calls))
    assert _synced_count() == before
    main_syncs = {"cuda_graph_flush": 1, "settled_snapshot": 1, "multigpu_clear": 0}[entry]
    assert len(_syncs(calls)) == main_syncs


def test_uninitialized_cuda_is_not_touched(monkeypatch):
    calls = _fake_torch(monkeypatch, reserved = [1, 1], initialized = False)
    assert cg.sync_other_cards() == 0
    assert calls == []


def test_kill_switch(monkeypatch):
    calls = _fake_torch(monkeypatch, reserved = [1, 1], current = 0)
    monkeypatch.setenv(SYNC_ENV, "0")
    _router_clear(calls)
    assert calls == [("empty",)]


def test_every_multigpu_empty_cache_goes_through_the_synced_helper():
    src = inspect.getsource(mg)
    assert "_torch().cuda.empty_cache()" not in src
    assert src.count("_empty_cache_synced()") >= 5


def test_tp2_free_cards_syncs_the_other_card_before_each_empty(monkeypatch):
    calls = _fake_torch(monkeypatch, reserved = [4 << 20, 8 << 20], current = 0)
    cards = [
        types.SimpleNamespace(type = "cuda", index = 0),
        types.SimpleNamespace(type = "cuda", index = 1),
    ]
    tp2._free_cards(cards)
    assert calls.count(("empty",)) == 2
    assert calls.index(("sync", 1)) < calls.index(("empty",))


@pytest.mark.parametrize("module", [tp2, lsp])
def test_multicard_modules_have_no_raw_empty_cache(module):
    assert "torch.cuda.empty_cache()" not in inspect.getsource(module)
