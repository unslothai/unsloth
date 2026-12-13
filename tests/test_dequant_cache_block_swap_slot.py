# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import pytest
import torch
from unsloth.kernels import dequant_cache as dc

GiB = 2**30


@pytest.fixture(autouse = True)
def _fresh(monkeypatch):
    print("dequant_cache imported from", dc.__file__)
    monkeypatch.setattr(dc, "_MODE", "auto")
    monkeypatch.setattr(dc, "_DISABLED", False)
    monkeypatch.setattr(dc, "_auto_allowed", lambda: True)
    monkeypatch.setattr(dc, "_ACTIVE", 1, raising = False)
    monkeypatch.setattr(dc, "_foreign_bytes", lambda index: 0, raising = False)
    for name in (
        "_TRANSIENT",
        "_SEEN",
        "_CALLS",
        "_ROWS_SEEN",
        "_ROWS_NEW",
        "_FOREIGN",
        "_CHECKED",
    ):
        getattr(dc, name).clear()
    dc.clear_dequant_cache()
    dc.STATS.clear()
    stats = {"allocated_bytes.all.current": 3 * GiB, "allocated_bytes.all.peak": 4 * GiB}
    monkeypatch.setattr(dc, "_usable", lambda index: (10 * GiB, 16 * GiB, stats))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda index = None: (10 * GiB, 16 * GiB))
    monkeypatch.setattr(dc, "_fraction", lambda index: 1.0, raising = False)
    dc._BUDGET[None] = GiB
    yield
    dc.clear_dequant_cache()
    # Module-level sets outlive monkeypatch: a device left in _SEEN arms the global optimizer step hook
    # for every later test in the worker.
    for name in (
        "_TRANSIENT",
        "_SEEN",
        "_CALLS",
        "_ROWS_SEEN",
        "_ROWS_NEW",
        "_FOREIGN",
        "_CHECKED",
    ):
        getattr(dc, name).clear()


def _decode(W):
    return lambda fresh: W.to(torch.bfloat16) * 0.5


def _lookup(W):
    return dc._lookup(W, None, _decode(W), torch.bfloat16, need = W.numel() * 2)


class _Slot:
    def __init__(self, numel):
        self.buf = torch.zeros(numel, dtype = torch.uint8)
        self.view = self.buf.view(8, numel // 8)

    def fetch(self, param, host):
        with torch.no_grad():
            self.buf.copy_(host.reshape(-1))
        param.data = self.view

    @staticmethod
    def evict(param):
        param.data = torch.empty(0, dtype = torch.uint8)


def _layers(n, numel = 64):
    hosts = [torch.full((8, numel // 8), 10 * (i + 1), dtype = torch.uint8) for i in range(n)]
    params = [
        torch.nn.Parameter(torch.empty(0, dtype = torch.uint8), requires_grad = False) for _ in range(n)
    ]
    return hosts, params


def test_a_slot_reused_by_the_next_layer_is_not_served_the_previous_layers_weight():
    slot = _Slot(64)
    hosts, params = _layers(3)
    for step in range(3):
        for p, host in zip(params, hosts):
            slot.fetch(p, host)
            assert p.data_ptr() == slot.buf.data_ptr() and p._version == 0
            out = _lookup(p)
            assert torch.equal(out, host.to(torch.bfloat16) * 0.5), (
                step,
                out[0, 0].item(),
                host[0, 0].item(),
            )
            slot.evict(p)
    assert dc.STATS["shared"] == 1 and dc.cached_count() == 0


def test_a_slot_with_one_owner_still_hits():
    slot = _Slot(64)
    hosts, params = _layers(1)
    slot.fetch(params[0], hosts[0])
    first = _lookup(params[0])
    for _ in range(3):
        slot.evict(params[0])
        slot.fetch(params[0], hosts[0])
        assert _lookup(params[0]) is first
    assert dc.STATS["hits"] == 3 and dc.STATS.get("shared", 0) == 0


def test_a_transposed_view_of_the_same_weight_still_hits():
    W = torch.nn.Parameter(torch.arange(64, dtype = torch.uint8).view(8, 8), requires_grad = False)
    first = dc._lookup(W.t(), None, _decode(W.t()), torch.bfloat16, need = 128)
    assert dc._lookup(W.t(), None, _decode(W.t()), torch.bfloat16, need = 128) is first
    assert dc.STATS["hits"] == 1


def test_a_freed_weight_at_a_reused_address_is_stale_not_shared():
    buf = torch.zeros(64, dtype = torch.uint8)
    old = torch.nn.Parameter(torch.empty(0, dtype = torch.uint8), requires_grad = False)
    old.data = buf.view(8, 8)
    _lookup(old)
    del old
    import gc

    gc.collect()
    assert dc.cached_count() == 0
    new = torch.nn.Parameter(torch.empty(0, dtype = torch.uint8), requires_grad = False)
    with torch.no_grad():
        buf.fill_(7)
    new.data = buf.view(8, 8)
    assert torch.equal(_lookup(new), buf.view(8, 8).to(torch.bfloat16) * 0.5)
    assert dc.STATS.get("shared", 0) == 0 and dc.cached_count() == 1


def _alias(param, shape):
    # Inductor's reinterpret_tensor, as a compiled backward passes a saved weight: no _base.
    from torch._C._dynamo.guards import _reinterpret_tensor
    return _reinterpret_tensor(param, shape, (1,) * len(shape), 0)


def test_a_compiled_backward_alias_of_the_cached_weight_still_hits():
    W = torch.nn.Parameter(torch.arange(64, dtype = torch.uint8).view(64, 1), requires_grad = False)
    first = _lookup(W)
    alias = _alias(W, (64, 1))
    assert alias._base is None and alias.data_ptr() == W.data_ptr()
    for _ in range(3):
        assert _lookup(alias) is first
    assert _lookup(W) is first
    assert dc.STATS["hits"] == 4 and dc.STATS.get("shared", 0) == 0 and dc.cached_count() == 1


def test_an_alias_into_a_slot_the_cached_layer_left_is_not_served_its_weight():
    slot = _Slot(64)
    hosts, params = _layers(2)
    slot.fetch(params[0], hosts[0])
    _lookup(params[0])
    slot.evict(params[0])
    slot.fetch(params[1], hosts[1])
    alias = _alias(params[1], (8, 8))
    assert torch.equal(_lookup(alias), hosts[1].to(torch.bfloat16) * 0.5)
    assert dc.STATS.get("hits", 0) == 0


def test_aliases_of_a_shared_slot_are_decoded_every_time():
    slot = _Slot(64)
    hosts, params = _layers(3)
    for _ in range(2):
        for p, host in zip(params, hosts):
            slot.fetch(p, host)
            want = host.to(torch.bfloat16) * 0.5
            assert torch.equal(_lookup(p), want)
            assert torch.equal(_lookup(_alias(p, (8, 8))), want)
            slot.evict(p)
    # Only the first layer's alias hits, before the next layer shows the slot is shared.
    assert dc.STATS["hits"] == 1 and dc.STATS["shared"] == 1 and dc.cached_count() == 0


def test_a_smaller_alias_at_the_cached_weights_address_is_not_served_its_weight():
    W = torch.nn.Parameter(torch.arange(64, dtype = torch.uint8).view(64, 1), requires_grad = False)
    _lookup(W)
    half = _alias(W, (32, 1))
    assert torch.equal(_lookup(half), W[:32].to(torch.bfloat16) * 0.5)
    assert dc.STATS.get("hits", 0) == 0
