# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A resident denoiser's CUDA graph after an edit gives it offload hooks (hook_resident_denoiser): the graph bakes the
weight addresses it recorded, so a replay after the weights moved reads freed memory (illegal address, NaN or wrong
pixels). It re-records at the new addresses, runs eager while a group streams, and keeps replaying when the weights
come back where they were. Fake torch, CPU only."""

from __future__ import annotations

import types

import pytest

import core.inference.diffusion_memory as dm
import core.inference.diffusion_offload_prefetch as op
from core.inference import diffusion_cuda_graph as cg

from .test_diffusion_cuda_graph import _FakeDiT, _t, stub_torch  # noqa: F401 - fixture


@pytest.fixture(autouse = True)
def _clean(monkeypatch):
    monkeypatch.setenv(cg.REAL_WARMUP_ENV, "0")
    cg._POOL_BOX[0] = None
    cg._BATCH_POOL_BOX[0] = None
    cg._LIVE_WRAPPERS.clear()
    cg._CAPTURE_STREAMS.clear()
    yield
    cg._POOL_BOX[0] = None
    cg._LIVE_WRAPPERS.clear()
    cg._CAPTURE_STREAMS.clear()


class _Weight:
    """A weight leaf: a device and a data pointer, which is all a recorded graph bakes in."""

    def __init__(
        self,
        ptr,
        device = "cuda:0",
    ):
        self.ptr = ptr
        self.device = device

    def data_ptr(self):
        return self.ptr


class _Group:
    def __init__(self, resident = True):
        self._unsloth_resident = resident


class _HookedDiT(_FakeDiT):
    def __init__(self):
        super().__init__()
        self.weights = [_Weight(0x1000), _Weight(0x2000)]
        self.groups: list = []

    def parameters(self):
        return list(self.weights)

    def buffers(self):
        return []

    def take_offload_hooks(self, monkeypatch):
        """What hook_resident_denoiser leaves: a group-offload hook registry, every group resident."""
        self.groups = [_Group(), _Group()]
        self._diffusers_hook = types.SimpleNamespace(hooks = {"group_offloading": object()})
        monkeypatch.setattr(dm, "_offload_groups", lambda m: list(getattr(m, "groups", []) or []))


def _step(handle):
    return handle(_t(), timestep = _t((1,)), return_dict = False)


def _graphed(module):
    handle = cg.GraphedForward(module).enable()
    _step(handle)
    _step(handle)
    assert handle.stats["captures"] == 1 and handle.stats["replays"] == 2
    return handle


def test_a_resident_graph_re_records_after_the_weights_move(stub_torch, monkeypatch):
    module = _HookedDiT()
    handle = _graphed(module)
    first = next(iter(handle.cache.values())).graph

    # The edit hooks the transformer: every weight goes to its host copy and comes back at a new address.
    module.take_offload_hooks(monkeypatch)
    module.weights = [_Weight(0x9000), _Weight(0xA000)]
    op.bump_placement_epoch()
    _step(handle)

    assert first.replays == 2, "replayed a graph over the freed weight addresses"
    assert handle.stats["captures"] == 2
    assert handle.stats["invalidations"] == 1
    _step(handle)
    assert next(iter(handle.cache.values())).graph.replays == 2


def test_a_resident_graph_runs_eager_while_an_offload_group_streams(stub_torch, monkeypatch):
    module = _HookedDiT()
    handle = _graphed(module)
    first = next(iter(handle.cache.values())).graph
    module.take_offload_hooks(monkeypatch)
    calls = module.calls

    # An oversized request streams a group: its weights sit on the host copy, onloaded by a hook a replay skips.
    module.groups[1]._unsloth_resident = False
    module.weights[1] = _Weight(0x5000, device = "cpu")
    op.bump_placement_epoch()
    _step(handle)
    _step(handle)

    assert first.replays == 2
    assert handle.stats["captures"] == 1, "recorded a resident graph over streamed weights"
    assert module.calls == calls + 2
    assert handle.stats["streamed_eager"] == 2


def test_the_graph_keeps_replaying_when_the_weights_come_back_where_they_recorded(
    stub_torch, monkeypatch
):
    module = _HookedDiT()
    handle = _graphed(module)
    first = next(iter(handle.cache.values())).graph
    module.take_offload_hooks(monkeypatch)
    op.bump_placement_epoch()  # hooked, every group resident at the recorded addresses
    _step(handle)
    assert first.replays == 3

    module.groups[1]._unsloth_resident = False
    saved = module.weights[1]
    module.weights[1] = _Weight(0x5000, device = "cpu")
    op.bump_placement_epoch()
    _step(handle)
    module.groups[1]._unsloth_resident = True
    module.weights[1] = saved
    op.bump_placement_epoch()
    _step(handle)

    assert first.replays == 4
    assert handle.stats["captures"] == 1
    assert handle.stats["invalidations"] == 0


def test_a_sealed_prompt_length_re_records_after_the_weights_move(stub_torch, monkeypatch):
    module = _HookedDiT()
    handle = cg.GraphedForward(module).enable()
    handle.length_varies = True
    _step(handle)
    _step(handle)
    cg.seal_lengths([handle])
    assert handle._sealed_scopes

    module.take_offload_hooks(monkeypatch)
    module.weights = [_Weight(0x9000), _Weight(0xA000)]
    op.bump_placement_epoch()
    _step(handle)
    _step(handle)

    # Same shapes at new addresses: not a new prompt length, so it records again instead of running eager for good.
    assert handle.stats["captures"] == 2
    assert handle.stats.get("length_eager", 0) == 0
    assert next(iter(handle.cache.values())).graph.replays == 2


def test_weights_are_walked_once_per_epoch_change_and_only_after_a_graph_recorded(
    stub_torch, monkeypatch
):
    module = _HookedDiT()
    handle = cg.GraphedForward(module).enable()
    reads = []
    real = cg._weights_token
    monkeypatch.setattr(cg, "_weights_token", lambda m: reads.append(1) or real(m))
    op.bump_placement_epoch()  # nothing recorded yet and no hooks: an epoch change walks nothing
    assert handle._resident_weights_streamed() is False
    assert reads == []
    _step(handle)
    _step(handle)
    assert handle.stats["captures"] == 1
    reads.clear()
    op.bump_placement_epoch()  # another component moved (a streamed text encoder): one walk, weights unmoved
    for _ in range(5):
        _step(handle)
    assert reads == [1]
    module.take_offload_hooks(monkeypatch)
    op.bump_placement_epoch()
    for _ in range(5):
        _step(handle)
    assert reads == [1, 1]
    assert handle.stats["captures"] == 1
    assert next(iter(handle.cache.values())).graph.replays == 12


def test_a_failed_hook_install_that_moved_the_weights_re_records(stub_torch, monkeypatch):
    """hook_resident_denoiser's failure branch: apply_group_offloading moved the weights to the host, a group did not
    stay resident, _unhook_and_return removed the hooks, copied the weights back to new storage and bumped the epoch.
    The graph never sees the hooks, yet its recorded addresses are freed: it must re-record."""
    module = _HookedDiT()
    handle = _graphed(module)
    first = next(iter(handle.cache.values())).graph

    module.weights = [
        _Weight(0x9000),
        _Weight(0xA000),
    ]  # back on the card, at new addresses, no hooks left
    op.bump_placement_epoch()
    _step(handle)

    assert first.replays == 2, "replayed a graph over the freed weight addresses"
    assert handle.stats["captures"] == 2
    assert handle.stats["invalidations"] == 1
    _step(handle)
    assert next(iter(handle.cache.values())).graph.replays == 2


def test_a_failed_hook_install_that_left_the_weights_in_place_keeps_replaying(
    stub_torch, monkeypatch
):
    module = _HookedDiT()
    handle = _graphed(module)
    first = next(iter(handle.cache.values())).graph

    op.bump_placement_epoch()  # unhooked again, every weight at the address the graph recorded
    _step(handle)
    _step(handle)

    assert first.replays == 4
    assert handle.stats["captures"] == 1, "re-recorded a graph whose weights did not move"
    assert handle.stats["invalidations"] == 0


def test_resident_graph_over_names_only_a_resident_wrapper(stub_torch):
    module = _HookedDiT()
    module.modules = lambda: [module]
    assert not dm._resident_graph_over(module)
    handle = cg.GraphedForward(module).enable()
    assert dm._resident_graph_over(module)
    handle.placement = object()
    assert not dm._resident_graph_over(module)


def test_unhooking_the_transformer_bumps_the_placement_epoch(monkeypatch):
    monkeypatch.setattr(dm, "_remove_group_offload_hooks", lambda m: None)
    monkeypatch.setattr(dm, "_return_module_tensors", lambda m, onload: None)
    before = op.placement_epoch()
    dm._unhook_and_return(types.SimpleNamespace(), "cuda:0", None)
    assert op.placement_epoch() > before
