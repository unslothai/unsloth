# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The pinned ModuleList streamer prefetches from its first forward (list order), on CPU with stub copies: an
out-of-order forward stops prefetching at once, wastes at most ``depth`` copies and teaches the order it ran."""

from __future__ import annotations

import contextlib

import pytest
import torch

import core.inference.diffusion_memory as dm
import core.inference.diffusion_offload_prefetch as op
import core.inference.diffusion_pinned_arena as arena

SEED_ENV = "UNSLOTH_DIFFUSION_SEED_LIST_ORDER"


class _Group:
    def __init__(self, modules, **_k):
        self.modules = list(modules)
        self.offload_leader = self.modules[0]
        self.stream = None
        self.cpu_param_dict = {}

    def offload_(self):
        return None


class _Stack(torch.nn.Module):
    def __init__(
        self,
        n: int = 6,
        width: int = 8,
    ) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.layers = torch.nn.ModuleList(torch.nn.Linear(width, width) for _ in range(n))
        self.run = None  # indices to run, in this order (None: list order)

    def forward(self, x):
        for i in self.run if self.run is not None else range(len(self.layers)):
            x = x + self.layers[i](x)
        return x


@pytest.fixture
def stub(monkeypatch):
    """stream_module_list on CPU: no pinning, no CUDA stream; copies are logged, not made."""
    monkeypatch.delenv(SEED_ENV, raising = False)
    monkeypatch.setattr(op, "_list_stream_refusal", lambda device: None)
    monkeypatch.setattr(op, "_go", lambda: type("_Go", (), {"ModuleGroup": _Group}))
    monkeypatch.setattr(dm, "_pin_budget_mib", lambda: 1 << 20)
    monkeypatch.setattr(dm, "install_group_offload_buffer_restore", lambda: True)
    monkeypatch.setattr(
        arena, "pinned_arena_for_group_offload", lambda **_k: contextlib.nullcontext(None)
    )
    monkeypatch.setattr(torch.cuda, "Stream", lambda *a, **k: None)
    log: list = []
    real = op.GroupPrefetcher

    class _Prefetcher(real):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.names = {id(g): i for i, g in enumerate(self.groups)}

        def _issue(
            self,
            group,
            must = True,
        ):
            log.append(("copy", self.names[id(group)]))
            self.ready[id(group)] = object()
            self.inflight_bytes += self.nbytes.get(id(group), 0)
            self.peak_inflight_bytes = max(self.peak_inflight_bytes, self.inflight_bytes)
            self.stats["copies"] += 1
            return True

        def _release(
            self,
            group,
            event,
            counted = True,
        ):
            if event is not None:
                self.stats["dropped"] += 1
            log.append(("free", self.names[id(group)]))
            if counted:
                self.inflight_bytes -= self.nbytes.get(id(group), 0)

        def _compute(self):
            return type("_C", (), {"wait_event": lambda _s, _e: None})()

        def _forget_disowned(self):
            return None

    monkeypatch.setattr(op, "GroupPrefetcher", _Prefetcher)
    return log


def _streamer(
    stack,
    spread = False,
    resident = 0,
):
    streamer = op.stream_module_list(stack, stack.layers, "cpu", resident, spread = spread)
    assert streamer is not None and streamer.streamed == len(stack.layers) - resident
    return streamer


def _run(stack, log):
    log.clear()
    with torch.no_grad():
        return stack(torch.ones(1, 8))


def test_the_first_forward_prefetches_in_list_order(stub):
    stack = _Stack()
    want = _Stack()(torch.ones(1, 8))
    streamer = _streamer(stack)
    pf = streamer.prefetcher
    assert torch.equal(_run(stack, stub), want)
    stats = dict(pf.stats)
    assert stats["prefetched"] == 6 and stats["missed"] == 0 and stats["copies"] == 6
    assert pf.order == [id(g) for g in streamer.groups]
    assert pf.peak_inflight_bytes <= pf.window and pf.inflight_bytes == 0 and not pf.ready
    assert torch.equal(_run(stack, stub), want)
    assert pf.stats["prefetched"] == 12 and pf.stats["missed"] == 0
    streamer.remove()


def test_spread_members_are_seeded_in_execution_order(stub):
    stack = _Stack(n = 8)
    streamer = _streamer(stack, spread = True, resident = 5)
    pf = streamer.prefetcher
    assert streamer.streamed_indices == sorted(streamer.streamed_indices)
    _run(stack, stub)
    assert pf.stats["prefetched"] == 3 and pf.stats["missed"] == 0
    assert [n for k, n in stub if k == "copy"] == [0, 1, 2]
    streamer.remove()


def test_the_kill_switch_keeps_the_recording_first_forward(stub, monkeypatch):
    monkeypatch.setenv(SEED_ENV, "0")
    stack = _Stack()
    streamer = _streamer(stack)
    pf = streamer.prefetcher
    assert pf.order == []
    _run(stack, stub)
    assert pf.stats["prefetched"] == 0 and pf.stats["copies"] == 6
    assert pf.order == [id(g) for g in streamer.groups]
    _run(stack, stub)
    assert pf.stats["prefetched"] == 6
    streamer.remove()


@pytest.mark.parametrize(
    "run",
    [
        [1, 0, 2, 3, 4, 5],  # swapped head
        [0, 1, 3, 2, 4, 5],  # swapped middle
        [0, 1, 2, 3],  # stops early (an encoder read from a middle layer)
        [0, 2, 4],  # skips members
        [0, 0, 1, 2, 3, 4, 5],  # a shared member runs twice
    ],
)
def test_an_out_of_order_first_forward_falls_back_and_learns_its_order(stub, run):
    stack = _Stack()
    want = _Stack()
    want.run = run
    want = want(torch.ones(1, 8))
    streamer = _streamer(stack)
    pf = streamer.prefetcher
    groups = streamer.groups
    stack.run = run
    assert torch.equal(_run(stack, stub), want)
    copies = [n for k, n in stub if k == "copy"]
    # wrong-order copies: at most depth, plus the first queued at begin
    assert set(run) <= set(copies)
    assert len(copies) - len(set(run)) <= pf.depth + 1
    assert pf.inflight_bytes == 0 and not pf.ready
    # the first mismatch stopped the seeded order: no copy ahead after it
    first_off = next((i for i, (a, b) in enumerate(zip(run, range(6))) if a != b), len(run))
    ahead = [n for n in copies[first_off + 2 :] if n not in run]
    assert not ahead
    assert pf.order == [id(groups[i]) for i in run]
    before = dict(pf.stats)
    assert torch.equal(_run(stack, stub), want)
    if len(set(run)) == len(run):
        assert pf.stats["missed"] == before["missed"]
        assert pf.stats["prefetched"] - before["prefetched"] == len(run)
    streamer.remove()


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs CUDA")
@pytest.mark.parametrize("seed", ["1", "0"])
def test_cuda_first_forward_is_bit_identical_and_prefetched(monkeypatch, seed):
    """Real pinned copies and events: the seeded first forward matches the resident result bit for bit."""
    monkeypatch.setenv(SEED_ENV, seed)
    monkeypatch.setattr(dm, "_pin_budget_mib", lambda: 1 << 20)
    ref = _Stack(n = 6, width = 64).cuda().eval()
    stack = _Stack(n = 6, width = 64).eval()
    streamer = op.stream_module_list(stack, stack.layers, "cuda", 1)
    assert streamer is not None and streamer.streamed == 5
    x = torch.randn(4, 64, device = "cuda")
    with torch.no_grad():
        want = ref(x)
        assert torch.equal(stack(x), want)
        torch.cuda.synchronize()
        first = dict(streamer.stats())
        assert torch.equal(stack(x), want)
    torch.cuda.synchronize()
    assert first["missed"] == 0
    assert first["prefetched"] == (5 if seed == "1" else 0)
    assert streamer.stats()["prefetched"] - first["prefetched"] == 5
    assert streamer.prefetcher.inflight_bytes == 0 and not streamer.prefetcher.ready
    streamer.remove()


def test_the_list_ends_where_the_caller_runs_out_of_room(stub):
    stack = _Stack()
    want = _Stack()(torch.ones(1, 8))
    asked = []

    def two(block):
        asked.append(block)
        return len(asked) < 3

    streamer = op.stream_module_list(stack, stack.layers, "cpu", 1, keep_going = two)
    assert streamer.streamed == 2 and len(streamer.groups) == 2 and asked == list(stack.layers)[1:4]
    assert streamer.streamed_indices == [1, 2]
    assert streamer.pinned_bytes == sum(op._group_nbytes(g) for g in streamer.groups)
    hooked = [bool(layer._forward_pre_hooks) for layer in stack.layers]
    assert hooked == [False, True, True, False, False, False]
    assert torch.equal(_run(stack, stub), want)
    streamer.remove()
    # no room at all, or an error (a cancelled load): the caller's own streamer takes the members
    assert op.stream_module_list(stack, stack.layers, "cpu", 1, keep_going = lambda b: False) is None
    assert op.stream_module_list(stack, stack.layers, "cpu", 1, keep_going = lambda b: 1 / 0) is None
    assert not any(layer._forward_pre_hooks for layer in stack.layers)
