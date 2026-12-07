# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""install_group_prefetch seeds a block_level streamed module's prefetch order (top group, then its block list) so
the first forward prefetches too. CPU checks use fake groups; CUDA checks use real diffusers stream groups."""

from __future__ import annotations

import copy
import types

import pytest
import torch

import core.inference.diffusion_memory as dm
import core.inference.diffusion_offload_prefetch as op

SEED_ENV = "UNSLOTH_DIFFUSION_SEED_GROUP_ORDER"


@pytest.fixture(autouse = True)
def _clean_env(monkeypatch):
    for name in (
        op.ASYNC_PREFETCH_ENV,
        op.PREFETCH_DEPTH_ENV,
        SEED_ENV,
        "UNSLOTH_DIFFUSION_PARTIAL_RESIDENT",
        "UNSLOTH_DIFFUSION_GROUP_OFFLOAD_PIN",
        "UNSLOTH_DIFFUSION_PIN_TOP_GROUP",
    ):
        monkeypatch.delenv(name, raising = False)


class _Block(torch.nn.Module):
    """A Wan-like block: registers attn2 before norm2 and ffn before norm3 (leaf order != run order)."""

    def __init__(self, width: int = 4) -> None:
        super().__init__()
        self.norm1 = torch.nn.LayerNorm(width)
        self.attn1 = torch.nn.Linear(width, width)
        self.attn2 = torch.nn.Linear(width, width)
        self.norm2 = torch.nn.LayerNorm(width)
        self.ffn = torch.nn.Linear(width, width)
        self.norm3 = torch.nn.LayerNorm(width)


class _Model(torch.nn.Module):
    def __init__(self, n: int = 4) -> None:
        super().__init__()
        self.patch_embedding = torch.nn.Linear(4, 4)
        self.blocks = torch.nn.ModuleList(_Block() for _ in range(n))
        self.proj_out = torch.nn.Linear(4, 4)


def _group(*modules):
    return types.SimpleNamespace(modules = list(modules))


def test_block_level_groups_are_seeded_in_block_order():
    model = _Model()
    groups = [_group(b) for b in model.blocks]
    assert op.seeded_group_order(model, groups) == [id(g) for g in groups]


def test_adopted_top_group_runs_first():
    model = _Model()
    top = _group(model.patch_embedding, model.proj_out)
    groups = [top] + [_group(b) for b in model.blocks]
    assert op.seeded_group_order(model, groups, top) == [id(g) for g in groups]
    # a top group anywhere but first is not the block_level layout
    assert op.seeded_group_order(model, groups[1:] + [top], top) == []


def test_resident_blocks_without_a_group_keep_the_rest_in_order():
    model = _Model(6)
    groups = [_group(model.blocks[i]) for i in (0, 2, 3, 5)]
    assert op.seeded_group_order(model, groups) == [id(g) for g in groups]


def test_leaf_level_groups_are_never_seeded():
    model = _Model()
    leaves = [m for m in model.modules() if isinstance(m, (torch.nn.Linear, torch.nn.LayerNorm))]
    assert op.seeded_group_order(model, [_group(m) for m in leaves]) == []
    # even a leaf group per block member list in registration order (attn2 before norm2) is refused
    block_leaves = [m for b in model.blocks for m in b.children()]
    assert op.seeded_group_order(model, [_group(m) for m in block_leaves]) == []


def test_other_layouts_record_the_first_forward():
    model = _Model()
    blocks = list(model.blocks)
    # out of order, a group spanning two blocks, a group outside the list, no groups
    assert op.seeded_group_order(model, [_group(blocks[1]), _group(blocks[0])]) == []
    assert op.seeded_group_order(model, [_group(blocks[0], blocks[1])]) == []
    assert op.seeded_group_order(model, [_group(blocks[0]), _group(model.proj_out)]) == []
    assert op.seeded_group_order(model, [_group(blocks[0]), _group(blocks[0])]) == []

    class _Two(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.doubles = torch.nn.ModuleList(torch.nn.Linear(2, 2) for _ in range(2))
            self.single = torch.nn.ModuleList(torch.nn.Linear(2, 2) for _ in range(2))

    two = _Two()
    groups = [_group(b) for b in list(two.doubles) + list(two.single)]
    assert op.seeded_group_order(two, groups) == []


class _Named:
    def __init__(self, name: str):
        self.name = name


def _cpu_prefetcher(
    names,
    depth = 2,
    nbytes = 10,
):
    """A GroupPrefetcher whose copies are logged, not made (no CUDA)."""
    groups = [_Named(n) for n in names]
    pf = op.GroupPrefetcher.__new__(op.GroupPrefetcher)
    pf.module = None
    pf.device = torch.device("cpu")
    pf.depth = depth
    pf.groups = groups
    pf.by_id = {id(g): g for g in groups}
    pf.nbytes = {id(g): nbytes for g in groups}
    pf.window = (depth + 1) * nbytes
    pf.ready, pf.inflight_bytes, pf.peak_inflight_bytes = {}, 0, 0
    pf.order, pf.seen, pf.pos, pf.active, pf.on_order, pf.pending = [], [], 0, False, False, False
    pf.stream, pf.fence_first = None, False
    pf.stats = {"forwards": 0, "copies": 0, "prefetched": 0, "missed": 0, "dropped": 0}
    log: list = []

    def issue(group, must = True):
        log.append(group.name)
        pf.ready[id(group)] = object()
        pf.inflight_bytes += pf.nbytes[id(group)]
        pf.peak_inflight_bytes = max(pf.peak_inflight_bytes, pf.inflight_bytes)
        return True

    def release(
        group,
        event,
        counted = True,
    ):
        if counted:
            pf.inflight_bytes -= pf.nbytes[id(group)]

    pf._issue = issue
    pf._release = release
    pf._compute = lambda: types.SimpleNamespace(wait_event = lambda e: None)
    pf.owns = lambda g: not getattr(g, "resident", False)
    return pf, groups, log


def _forward(pf, groups):
    pf.begin()
    for g in groups:
        if pf.owns(g):
            pf.onload(g)
            pf.offload(g)
    pf.end()


def test_seeded_first_forward_prefetches_ahead():
    pf, groups, log = _cpu_prefetcher("abcdef")
    _forward(pf, groups)
    assert pf.stats["prefetched"] == 0  # unseeded: the first forward only records

    pf, groups, log = _cpu_prefetcher("abcdef")
    pf.order, pf.seeded = [id(g) for g in groups], True
    pf.begin()
    pf.onload(groups[0])
    assert log == ["a", "b", "c"]
    for g in groups:
        if g is not groups[0]:
            pf.onload(g)
        pf.offload(g)
    pf.end()
    assert pf.stats["prefetched"] == 6 and pf.stats["missed"] == 0
    assert pf.order == [id(g) for g in groups] and pf.inflight_bytes == 0


def test_groups_made_resident_after_seeding_leave_the_order():
    pf, groups, log = _cpu_prefetcher("abcdef")
    pf.order, pf.seeded = [id(g) for g in groups], True
    for g in groups[:2]:
        g.resident = True
    _forward(pf, groups)
    assert pf.stats["prefetched"] == 4 and pf.stats["missed"] == 0
    assert pf.order == [id(g) for g in groups[2:]]
    assert "seeded" not in pf.__dict__


def test_a_wrong_seed_falls_back_and_records_the_run_order():
    pf, groups, log = _cpu_prefetcher("abcdef")
    pf.order, pf.seeded = [id(g) for g in groups], True
    ran = groups[::-1]
    _forward(pf, ran)
    assert pf.order == [id(g) for g in ran] and pf.inflight_bytes == 0 and not pf.ready
    missed = pf.stats["missed"]
    log.clear()
    _forward(pf, ran)
    assert pf.stats["missed"] == missed and log[:3] == ["f", "e", "d"]


def test_static_step_skip_matches_a_seeded_first_forward():
    blocks = [torch.nn.Linear(1, 1) for _ in range(4)]
    groups = [types.SimpleNamespace(modules = [b]) for b in blocks]
    ids = [id(g) for g in groups]
    pf, _, _ = _cpu_prefetcher("abcd")
    pf.groups, pf.by_id = groups, dict(zip(ids, groups))
    pf.nbytes = {gid: 10 for gid in ids}
    pf.order, pf.seeded = list(ids), True
    module = types.SimpleNamespace(**{op.PREFETCHER_ATTR: pf})
    pf.begin()
    op.match_skipped_order(module, blocks[:2], skipping = True)
    assert pf.order == ids[2:] and pf.on_order
    op.match_skipped_order(module, blocks[:2], skipping = False)
    assert pf.order == ids and pf.on_order


_needs_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason = "diffusers stream group offload copies on a CUDA stream; the CPU tests above cover the order logic",
)


def _cuda():
    pytest.importorskip("diffusers.hooks")


class _Net(torch.nn.Module):
    def __init__(
        self,
        width = 1024,
        blocks = 8,
    ):
        super().__init__()
        self.proj_in = torch.nn.Linear(64, width)
        self.blocks = torch.nn.ModuleList(torch.nn.Linear(width, width) for _ in range(blocks))
        self.proj_out = torch.nn.Linear(width, 64)

    def forward(self, x):
        x = self.proj_in(x)
        for block in self.blocks:
            x = torch.nn.functional.gelu(block(x))
        return self.proj_out(x)


def _first_forward_stats(net, x):
    pf = op.module_prefetcher(net)
    assert pf is not None
    seeded = list(pf.order)
    with torch.no_grad():
        got = net(x)
    torch.cuda.synchronize()
    return pf, seeded, got, dict(pf.stats)


@_needs_cuda
@pytest.mark.parametrize("seed", [True, False])
def test_first_streamed_forward_prefetches_and_matches_the_recorded_order(seed, monkeypatch):
    _cuda()
    if not seed:
        monkeypatch.setenv(SEED_ENV, "0")
    torch.manual_seed(0)
    net = _Net()
    ref = copy.deepcopy(net).cuda()
    pipe = types.SimpleNamespace(transformer = net, components = {"transformer": net})
    assert dm._apply_group_offload(pipe, "cuda", None)
    x = torch.randn(4, 64, device = "cuda")
    pf, seeded, got, stats = _first_forward_stats(net, x)
    with torch.no_grad():
        want = ref(x)
    assert torch.equal(got, want)
    if seed:
        assert seeded == pf.order and len(seeded) == len(net.blocks)
        assert stats["prefetched"] > 0 and stats["missed"] == 0
    else:
        assert seeded == [] and stats["prefetched"] == 0
    with torch.no_grad():
        assert torch.equal(net(x), want)
    assert pf.peak_inflight_bytes <= pf.window


def _tiny_wan():
    transformer_wan = pytest.importorskip("diffusers.models.transformers.transformer_wan")
    torch.manual_seed(0)
    return transformer_wan.WanTransformer3DModel(
        patch_size = (1, 2, 2),
        num_attention_heads = 2,
        attention_head_dim = 64,
        in_channels = 4,
        out_channels = 4,
        text_dim = 32,
        freq_dim = 32,
        ffn_dim = 256,
        num_layers = 4,
        rope_max_seq_len = 32,
    ).eval()


@_needs_cuda
@pytest.mark.parametrize("offload_type", ["block_level", "leaf_level"])
def test_wan_seed_is_the_order_its_first_forward_runs(offload_type, monkeypatch):
    _cuda()
    from diffusers.hooks import apply_group_offloading

    net = _tiny_wan()
    ref = copy.deepcopy(net).cuda()
    kwargs = dict(
        onload_device = torch.device("cuda"),
        offload_device = torch.device("cpu"),
        offload_type = offload_type,
        use_stream = True,
        record_stream = True,
    )
    if offload_type == "block_level":
        kwargs["num_blocks_per_group"] = 1
    apply_group_offloading(net, **kwargs)
    assert op.install_group_prefetch(net, "cuda") > 0
    pf = op.module_prefetcher(net)
    seeded = list(pf.order)
    hidden = torch.randn(1, 4, 2, 8, 8, device = "cuda")
    t = torch.tensor([500], device = "cuda")
    text = torch.randn(1, 6, 32, device = "cuda")
    with torch.no_grad():
        got = net(hidden, t, text, return_dict = False)[0]
        want = ref(hidden, t, text, return_dict = False)[0]
    torch.cuda.synchronize()
    assert torch.equal(got, want)
    if offload_type == "block_level":
        assert seeded and seeded == pf.order  # what the first forward recorded
        assert pf.stats["prefetched"] > 0 and pf.stats["missed"] == 0
    else:
        assert seeded == [] and pf.stats["prefetched"] == 0
