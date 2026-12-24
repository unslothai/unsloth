# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""LTX-2.5: a parked companion's kept host copy is freed after its restore on a short ROCm host."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from core.inference import diffusion_memory as dm
from core.inference import diffusion_offload_prefetch as dop
from core.inference import rocm_bf16
from core.inference import video_ltx25 as v25

GIB = 1 << 30
RELEASE_ENV = "UNSLOTH_LTX25_PARK_RELEASE_HOST"


def _pipe(streamed_bytes: int, resident_bytes: int = 0):
    import torch

    torch.manual_seed(0)
    connectors = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.LayerNorm(8))
    connectors.register_buffer("table", torch.arange(4.0))
    streamed = SimpleNamespace(_unsloth_resident = False)
    resident = SimpleNamespace(_unsloth_resident = True)
    pf = SimpleNamespace(
        groups = [streamed, resident],
        nbytes = {id(streamed): streamed_bytes, id(resident): resident_bytes},
    )
    transformer = torch.nn.Linear(16, 16)
    transformer._test_pf = pf
    return SimpleNamespace(
        transformer = transformer, components = {"connectors": connectors, "transformer": transformer}
    )


@pytest.fixture
def host(monkeypatch):
    """A host of ``state['total']`` MiB with room for the park, ROCm on."""
    state = {"total": 15 << 10, "rocm": True}
    monkeypatch.setattr(dm, "_available_system_memory_mib", lambda: 64 << 10)
    monkeypatch.setattr(dm, "_host_ram_capacity_mib", lambda: state["total"])
    monkeypatch.setattr(dm, "_windows_commit_headroom_mib", lambda: None)
    monkeypatch.setattr(dm, "registered_pinned_empty", lambda nbytes, fill = None: None)
    monkeypatch.setattr(rocm_bf16, "is_rocm_torch", lambda torch: state["rocm"])
    monkeypatch.setattr(
        dop, "module_prefetchers", lambda m: [m._test_pf] if getattr(m, "_test_pf", None) else []
    )
    monkeypatch.delenv(RELEASE_ENV, raising = False)
    return state


def test_short_rocm_host_frees_the_kept_copy_and_the_next_park_still_round_trips(host, monkeypatch):
    import torch

    monkeypatch.setenv(RELEASE_ENV, "1")
    pipe = _pipe(streamed_bytes = 12 * GIB)
    connectors = pipe.components["connectors"]
    before = [t.detach().clone() for t in connectors.parameters()] + [connectors.table.clone()]
    released = getattr(v25, "_PARK_RELEASED", {"count": 0, "mib": 0})
    count0, mib0 = released["count"], released["mib"]
    for i in range(2):
        restore = v25._park_for_encode(pipe, "cpu", 1)
        assert callable(restore)
        assert v25._PARK_HOST_ATTR in connectors.__dict__
        restore()
        assert v25._PARK_HOST_ATTR not in connectors.__dict__
        assert released["count"] == count0 + i + 1
        assert all(
            torch.equal(a, b)
            for a, b in zip(list(connectors.parameters()) + [connectors.table], before)
        )
    assert released["mib"] >= mib0
    connectors(torch.ones(1, 8))


def test_gate_keeps_the_copy_on_a_roomy_host_cuda_no_stream_and_the_kill_switch(host, monkeypatch):
    kept = 6 * GIB
    short = _pipe(streamed_bytes = 12 * GIB)
    # 15 - 6 - 12 GiB is under the 4 GiB floor
    assert v25._park_release_wanted(short, "cuda:0", kept) is True
    # resident groups do not count
    assert v25._park_release_wanted(_pipe(4 * GIB, resident_bytes = 4 * GIB), "cuda:0", kept) is False
    assert v25._park_release_wanted(_pipe(0, resident_bytes = 12 * GIB), "cuda:0", kept) is False
    host["total"] = 121 << 10
    assert v25._park_release_wanted(short, "cuda:0", kept) is False
    host["total"] = 15 << 10
    host["rocm"] = False
    assert v25._park_release_wanted(short, "cuda:0", kept) is False
    host["rocm"] = True
    assert v25._park_release_wanted(short, "cpu", kept) is False
    monkeypatch.setenv(RELEASE_ENV, "0")
    assert v25._park_release_wanted(short, "cuda:0", kept) is False
    monkeypatch.setenv(RELEASE_ENV, "1")
    assert v25._park_release_wanted(_pipe(0), "cpu", kept) is True


def test_kept_copy_survives_the_restore_when_the_gate_says_keep(host):
    pipe = _pipe(streamed_bytes = 12 * GIB)
    connectors = pipe.components["connectors"]
    restore = v25._park_for_encode(pipe, "cpu", 1)
    first = connectors.__dict__[v25._PARK_HOST_ATTR][1]
    restore()
    assert connectors.__dict__[v25._PARK_HOST_ATTR][1] is first
    restore = v25._park_for_encode(pipe, "cpu", 1)
    assert connectors.__dict__[v25._PARK_HOST_ATTR][1] is first
    restore()
