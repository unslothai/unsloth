# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""offload_layers (block swap) fills one GPU slot with each swapped layer in turn: `p.data = slot_view` keeps the
pointer, leaves the parameter's version at 0, and a GGUF weight has no scales. The dequant cache must not serve
the previous layer's dense weight for the next one. Runs on CPU with a faked memory reading."""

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


def _decode(W):
    # Stands in for the GGUF decode: a function of the packed bytes only.
    return lambda fresh: W.to(torch.bfloat16) * 0.5


def _lookup(W):
    return dc._lookup(W, None, _decode(W), torch.bfloat16, need = W.numel() * 2)


class _Slot:
    """Block swap's fetch / evict: host bytes copied into one shared buffer, the parameter re-pointed at it."""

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
    # NF4 call sites pass W.t(): a new view object per call, owned by the same weight.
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
    assert dc.cached_count() == 0  # swept: its weight is gone though the buffer lives on
    new = torch.nn.Parameter(torch.empty(0, dtype = torch.uint8), requires_grad = False)
    with torch.no_grad():
        buf.fill_(7)
    new.data = buf.view(8, 8)
    assert torch.equal(_lookup(new), buf.view(8, 8).to(torch.bfloat16) * 0.5)
    assert dc.STATS.get("shared", 0) == 0 and dc.cached_count() == 1
