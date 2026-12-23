# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MiniMax-H3 on a card that holds part of the denoiser: only the blocks that stay streamed are pinned
(UNSLOTH_H3_DEFER_PARTIAL_PIN), and pin-deferred blocks upload through the pinned ring (UNSLOTH_H3_STAGED_PROMOTE).
CPU only: the ring's device copy is a host clone, so this checks routing and bytes, not speed."""

from __future__ import annotations

import contextlib
import types

import pytest

torch = pytest.importorskip("torch")
go = pytest.importorskip("diffusers.hooks.group_offloading")

import core.inference.diffusion_fast_load as fl  # noqa: E402
import core.inference.diffusion_memory as dm  # noqa: E402
import core.inference.diffusion_pinned_arena as arena  # noqa: E402
import core.inference.host_pinning as host_pinning  # noqa: E402
import core.inference.video_minimax_h3_residency as res  # noqa: E402
import core.inference.video_minimax_h3_te as te  # noqa: E402

CUDA0 = torch.device("cuda", 0)
PARTIAL_ENV = "UNSLOTH_H3_DEFER_PARTIAL_PIN"
STAGED_ENV = "UNSLOTH_H3_STAGED_PROMOTE"


class _Stream:
    def synchronize(self):
        return None


class _Group(go.ModuleGroup):
    """diffusers' own block group, lazily streamed; its pinned host copy is counted instead of taken from CUDA."""

    def __init__(
        self,
        seed: int,
        n: int = 32,
        int8: bool = False,
    ):
        lin = torch.nn.Linear(n, n)
        with torch.no_grad():
            lin.weight.copy_(torch.randn(n, n, generator = torch.Generator().manual_seed(seed)))
        if int8:
            from torchao.quantization import Int8DynamicActivationInt8WeightConfig, quantize_

            holder = torch.nn.Sequential(lin)
            quantize_(holder, Int8DynamicActivationInt8WeightConfig(version = 2))
            lin = holder[0]
        lin.requires_grad_(False)
        self.lin, self.pins = lin, 0
        super().__init__(
            modules = [lin],
            offload_device = torch.device("cpu"),
            onload_device = CUDA0,
            offload_leader = lin,
        )
        self.want = _bytes(lin)
        self.stream, self.low_cpu_mem_usage = _Stream(), True
        self.cpu_param_dict = {p: p for p in lin.parameters()}
        self.pins = 0

    def _init_cpu_param_dict(self):
        self.pins += 1
        return {p: res._host_alias(p) for p in self.lin.parameters()}


def _leaves(module):
    return [leaf for p in module.parameters() for leaf in res._host_leaves(p)]


def _bytes(module):
    return [leaf.detach().clone() for leaf in _leaves(module)]


@pytest.fixture
def ring(monkeypatch):
    for name in (PARTIAL_ENV, STAGED_ENV, "UNSLOTH_H3_DEFER_RESIDENT_PIN", res.H3_BLOCK_PIN_ENV):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: _Stream())
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(host_pinning, "host_pinning_allowed", lambda *a, **k: True)
    monkeypatch.setattr(dm, "_pinned_memory_capped", lambda: False)
    monkeypatch.setattr(te, "h3_te_pin_allowed", lambda *a, **k: True)
    monkeypatch.setattr(
        arena,
        "pinned_arena_for_group_offload",
        lambda **k: contextlib.nullcontext(
            types.SimpleNamespace(payload_bytes = 0, reserved_bytes = 0)
        ),
    )
    monkeypatch.setattr(fl, "_UPLOAD_MIN_TOTAL_BYTES", 0)
    monkeypatch.setattr(fl, "_UPLOAD_MIN_TENSOR_BYTES", 0)
    monkeypatch.setattr(
        fl, "_same_device", lambda a, b: True
    )  # the ring's host clones stand in for cuda:0
    monkeypatch.setattr(res, "H3_DEFER_PARTIAL_MIN_BYTES", 1, raising = False)
    calls: list = []

    def copy(sources, device):
        calls.append(len(sources))
        return [s.detach().clone() for s in sources]

    monkeypatch.setattr(fl, "_ring_copy", copy)
    return calls


def _residency(monkeypatch, n_blocks: int, **kw):
    r = res.H3Residency.__new__(res.H3Residency)
    r.__dict__.update(
        top = None,
        top_bytes = 0,
        device = "cuda",
        logger = None,
        max_blocks = 0,
        te_share = None,
        host_yield = None,
        host_top_up = None,
        released_bytes = 0,
        topped_bytes = 0,
        compacted_bytes = 0,
        compact_pending = False,
        blocks = [_Group(i, **kw) for i in range(n_blocks)],
    )
    r.block_bytes = [res.group_payload_bytes(g) for g in r.blocks]
    monkeypatch.setattr(res, "h3_offload_groups", lambda _t: (None, r.blocks))
    return r


def _place(r, budget):
    """The loader's order: defer, pin what stays streamed, fit, pin what the fit left over."""
    assert res.defer_resident_block_pins(r, budget)
    pinned = res.pin_streamed_block_groups(torch.nn.Module())
    r.fit(budget, initial = True)
    res.pin_deferred_block_groups(torch.nn.Module())
    return pinned


def test_a_partial_fit_pins_only_the_streamed_blocks(monkeypatch, ring):
    r = _residency(monkeypatch, 5)
    assert _place(r, sum(r.block_bytes[:3])) == (2, 2)
    assert r.resident_blocks() == 3
    assert [g.pins for g in r.blocks] == [0, 0, 0, 1, 1]  # main pins all five, then drops three
    assert not any(g.low_cpu_mem_usage for g in r.blocks)  # the stream prefetch can engage
    assert r.released_bytes == sum(r.block_bytes[:3])
    for g in r.blocks:
        assert all(torch.equal(a, b) for a, b in zip(_leaves(g.lin), g.want))


@pytest.mark.parametrize("int8", [False, True])
def test_deferred_blocks_upload_through_the_ring_byte_for_byte(monkeypatch, ring, int8):
    if int8:
        pytest.importorskip("torchao")
    r = _residency(monkeypatch, 3, int8 = int8)
    hosts = {leaf.data_ptr() for g in r.blocks for leaf in _leaves(g.lin)}
    # this host has no CUDA: a weight the ring did not stage would fail its own .to("cuda")
    _place(r, sum(r.block_bytes))
    assert len(ring) == 1 and ring[0] >= len(hosts)  # one ring for all blocks
    for g in r.blocks:
        assert res.is_resident(g) and g.pins == 0
        assert all(torch.equal(a, b) for a, b in zip(_leaves(g.lin), g.want))
        assert not {leaf.data_ptr() for leaf in _leaves(g.lin)} & hosts


def test_a_smaller_fit_than_predicted_pins_the_leftovers(monkeypatch, ring):
    r = _residency(monkeypatch, 4)
    assert res.defer_resident_block_pins(r, sum(r.block_bytes[:3]))
    assert res.pin_streamed_block_groups(torch.nn.Module()) == (1, 1)
    r.fit(r.block_bytes[0], initial = True)
    assert res.pin_deferred_block_groups(torch.nn.Module())[0] == 2
    assert [g.pins for g in r.blocks] == [0, 1, 1, 1]


def test_small_prefixes_and_the_kill_switch_keep_the_up_front_pin(monkeypatch):
    monkeypatch.delenv(PARTIAL_ENV, raising = False)
    gb = 10**9
    blocks = [int(0.389 * gb)] * 50
    assert res.h3_deferred_prefix(int(0.8 * gb), blocks, int(13.37 * gb))[0] == 32  # RTX 3090
    assert res.h3_deferred_prefix(int(0.8 * gb), blocks, int(4.65 * gb)) is None  # 16 GB card
    assert res.h3_deferred_prefix(int(0.8 * gb), blocks, int(0.36 * gb)) is None  # 12 GB card
    assert res.h3_deferred_prefix(int(0.8 * gb), blocks, 38 * gb)[0] == 50  # whole fit, as before
    monkeypatch.setenv(PARTIAL_ENV, "0")
    assert res.h3_deferred_prefix(int(0.8 * gb), blocks, int(13.37 * gb)) is None
    assert res.h3_deferred_prefix(int(0.8 * gb), blocks, 38 * gb)[0] == 50


def test_the_staged_kill_switch_skips_the_ring(monkeypatch, ring):
    monkeypatch.setenv(STAGED_ENV, "0")
    r = _residency(monkeypatch, 2)
    assert res.defer_resident_block_pins(r, sum(r.block_bytes))
    with res._staged_promote(r.blocks, "cuda") as staged:
        assert staged == 0
    assert ring == []


def test_prediction_covers_the_block_prefix(monkeypatch):
    from core.inference import video

    monkeypatch.delenv(PARTIAL_ENV, raising = False)
    monkeypatch.setattr(res, "H3_DEFER_PARTIAL_MIN_BYTES", 1, raising = False)
    net = torch.nn.Module()
    net.top = torch.nn.Linear(4, 4)
    net.transformer_blocks = torch.nn.ModuleList(torch.nn.Linear(64, 64) for _ in range(4))
    size = lambda m: sum(p.numel() * p.element_size() for p in m.parameters())  # noqa: E731
    want = size(net.top) + 2 * size(net.transformer_blocks[0])
    fam = types.SimpleNamespace(resolution_presets = ((1344, 768),), default_num_frames = 121)
    monkeypatch.setattr(video, "_h3_residency_budget_bytes", lambda *a, **k: want + 1)
    got = video._h3_resident_pin_deferral(fam, net, "cuda", te_streamed = True, te_scheme = "int8")
    assert got == want


@pytest.mark.parametrize("budget_mib, up_front", [(1 << 20, True), (2048, False)])
def test_the_rest_pins_up_front_only_with_room(monkeypatch, ring, budget_mib, up_front):
    monkeypatch.delenv(dm.GROUP_OFFLOAD_PIN_ENV, raising = False)
    monkeypatch.setattr(dm, "_pin_budget_mib", lambda *a, **k: budget_mib)
    monkeypatch.setattr(dm, "host_pinning_allowed", lambda *a, **k: True)
    r = _residency(monkeypatch, 3, n = 1024)
    assert res.defer_resident_block_pins(r, r.block_bytes[0])
    assert res.streamed_rest_pins_up_front(r) is up_front


@pytest.mark.parametrize("int8", [False, True])
@pytest.mark.parametrize("moved", [False, True])
def test_a_failed_promotion_leaves_every_block_streamed_and_pinned(monkeypatch, ring, moved, int8):
    """The loader's own recovery: release_all, then pin what was deferred; also when the block's weights had moved."""
    if int8:
        pytest.importorskip("torchao")
    r = _residency(monkeypatch, 5, int8 = int8)
    budget = sum(r.block_bytes[:3])
    assert res.defer_resident_block_pins(r, budget)
    assert res.pin_streamed_block_groups(torch.nn.Module()) == (2, 2)
    promote = res._promote_group

    def failing(group):
        if group is r.blocks[1]:
            if moved:
                promote(group)
            raise torch.cuda.OutOfMemoryError("no room")
        promote(group)

    monkeypatch.setattr(res, "_promote_group", failing)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        r.fit(budget, initial = True)
    res.release_all(r)
    assert res.pin_deferred_block_groups(torch.nn.Module())[0] == 3
    assert [g.pins for g in r.blocks] == [1] * 5 and r.resident_blocks() == 0
    assert not any(getattr(g, res._PIN_DEFERRED_ATTR, False) for g in r.blocks)
    for g in r.blocks:
        assert all(torch.equal(a, b) for a, b in zip(_leaves(g.lin), g.want))


def test_the_background_pin_takes_only_the_streamed_blocks(monkeypatch, ring):
    r = _residency(monkeypatch, 5)
    assert res.defer_resident_block_pins(r, sum(r.block_bytes[:3]))
    seen: list = []

    class Pinner:
        def __init__(self, _transformer, groups, *_a, **_k):
            seen.extend(groups)

        def start(self):
            return None

    monkeypatch.setattr(res, "_h3_block_pinner_cls", lambda: Pinner)
    monkeypatch.setattr(dm, "_background_pin_enabled", lambda *a, **k: True)
    monkeypatch.setattr(dm, "_fast_pin_supported", lambda *a, **k: True)
    monkeypatch.setattr(dm, "install_group_pin_wait", lambda: True)
    pipe = types.SimpleNamespace()
    assert res.defer_streamed_block_pins(pipe, torch.nn.Module(), "cuda") is not None
    assert seen == r.blocks[3:]


def test_a_partial_deferral_reads_free_vram_again_before_the_fit():
    reads: list = []

    def read(value):
        return lambda: reads.append(value) or value

    assert (
        res.h3_initial_fit_budget(10, False, read(7)) == 7
    )  # another program took VRAM while the rest was pinned
    assert res.h3_initial_fit_budget(10, False, read(12)) == 10
    assert res.h3_initial_fit_budget(None, False, read(5)) == 5
    assert reads == [7, 12, 5]
    assert res.h3_initial_fit_budget(10, True, read(7)) == 10 and reads == [7, 12, 5]


def test_amd_keeps_the_up_front_pin_and_the_per_tensor_copies(monkeypatch, ring):
    import core.inference.rocm_bf16 as rocm

    monkeypatch.setattr(rocm, "is_rocm_torch", lambda _torch: True)
    assert res.h3_deferred_prefix(0, [4, 4], 4) is None
    assert res.h3_deferred_prefix(0, [4, 4], 8) == (2, 8)  # a whole fit was deferred before too
    r = _residency(monkeypatch, 2)
    assert res.defer_resident_block_pins(r, sum(r.block_bytes))
    with res._staged_promote(r.blocks, "cuda") as staged:
        assert staged == 0
    assert ring == []
