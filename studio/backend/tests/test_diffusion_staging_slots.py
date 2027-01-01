# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Streamed weights in ordinary RAM reach the card through a few reused page-locked slots."""

from __future__ import annotations

import contextlib
import gc
import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")

import core.inference.diffusion_memory as dm  # noqa: E402
import core.inference.diffusion_offload_prefetch as op  # noqa: E402
import core.inference.diffusion_staging_slots as ss  # noqa: E402

MIB = 1 << 20
BLOCKS, WIDTH = 6, 1024  # 4 MiB a weight, 8 MiB a block


class _Block(torch.nn.Module):
    seen = None

    def __init__(self):
        super().__init__()
        self.a = torch.nn.Linear(WIDTH, WIDTH)
        self.b = torch.nn.Linear(WIDTH, WIDTH, bias = False)

    def forward(self, x):
        if self.seen is not None:
            self.seen.append((self.a.weight.data, self.b.weight.data))
            return x
        return x + self.b(torch.tanh(self.a(x)))


class _Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = torch.nn.ModuleList(_Block() for _ in range(BLOCKS))

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x


class _Stream:
    def wait_event(self, event):
        pass

    def wait_stream(self, other):
        pass


@pytest.fixture
def pc(monkeypatch):
    """A streamed model in ordinary RAM and a stand-in card, whose copies end late when ``slow``."""
    from diffusers.hooks import apply_group_offloading

    state = types.SimpleNamespace(spare = 0, slow = False, own = [], slots = 0, waits = 0)

    class Event:
        done = False

        def record(self, stream = None):
            pass

        def query(self):
            return self.done or not state.slow

        def synchronize(self):
            state.waits += 0 if self.query() else 1
            self.done = True

    monkeypatch.delenv(ss.STAGING_SLOTS_ENV, raising = False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: _Stream())
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "Event", Event)

    def pin_memory(self, *_a, **_k):
        state.own.append(self.numel() * self.element_size())
        return self.clone()

    monkeypatch.setattr(torch.Tensor, "pin_memory", pin_memory)

    def page_locked(size):
        state.slots += 1
        return torch.empty(size, dtype = torch.uint8)

    monkeypatch.setattr(ss, "_page_locked", page_locked)
    monkeypatch.setattr(ss, "SLOT_BYTES", MIB)
    monkeypatch.setattr(ss, "MIN_SLOTS", 3)
    monkeypatch.setattr(ss, "_SHARED", [None])
    monkeypatch.setattr(dm, "_pin_budget_mib", lambda *a, **k: state.spare)

    torch.manual_seed(0)
    state.whole = _Net()

    def load(wrap = None, depth = 2):
        net = _Net()
        net.load_state_dict(state.whole.state_dict())
        net.requires_grad_(False)
        for block in net.blocks if wrap is not None else ():
            block.a.weight, block.b.weight = wrap(block.a.weight), wrap(block.b.weight)
        cpu = torch.device("cpu")
        apply_group_offloading(
            net,
            onload_device = cpu,
            offload_device = cpu,
            offload_type = "block_level",
            num_blocks_per_group = 1,
        )
        stream = _Stream()
        for g in dm._offload_groups(net):
            g.stream, g.record_stream = stream, True
            g.cpu_param_dict = {t: t.data for t in op._group_tensors(g)}
        assert op.install_group_prefetch(net, "cuda", depth = depth)
        pf = op.module_prefetcher(net)
        pf.device = cpu
        return net, pf

    state.load = load
    state.x = torch.randn(2, WIDTH)
    return state


def _run(
    pc,
    net,
    times = 3,
):
    with torch.no_grad():
        for _ in range(times):
            assert torch.equal(net(pc.x), pc.whole(pc.x))


@pytest.mark.parametrize("slow", [False, True])
def test_a_pc_short_of_ram_page_locks_a_few_slots_only(pc, slow):
    pc.slow = slow
    net, pf = pc.load()
    _run(pc, net)
    big = [n for n in pc.own if n >= MIB]
    assert not big, f"{sum(big) >> 20} MiB were page-locked, a copy for each weight"
    assert pc.slots <= ss.MIN_SLOTS
    assert (pc.waits > 0) is slow
    assert pf.peak_staged_bytes < MIB, "only the small weights still count against the window"


def test_with_ram_to_spare_a_slow_card_gets_the_whole_window_before_anyone_waits(pc):
    pc.slow, pc.spare = True, 4096
    net, pf = pc.load()
    _run(pc, net)
    assert ss.MIN_SLOTS < pc.slots <= pf.window // MIB


@pytest.mark.parametrize("spare", [0, 4096])
def test_a_small_window_gets_no_more_slots_than_it_holds(pc, monkeypatch, spare):
    """A text encoder's window can be smaller than the slots that are always allowed."""
    pc.slow, pc.spare = True, spare
    monkeypatch.setattr(ss, "MIN_SLOTS", 100)
    net, pf = pc.load()
    _run(pc, net)
    assert pc.slots == pf.window // MIB


def test_copies_that_have_landed_need_no_more_slots(pc):
    pc.spare = 4096
    net, _pf = pc.load()
    _run(pc, net)
    assert pc.slots == 1 and pc.waits == 0


def test_the_switch_gives_each_weight_its_own_copy_again(pc, monkeypatch):
    monkeypatch.setenv(ss.STAGING_SLOTS_ENV, "0")
    net, _pf = pc.load()
    _run(pc, net, 1)
    assert pc.slots == 0 and sum(n >= MIB for n in pc.own) == 2 * BLOCKS


def test_two_models_share_the_slots_and_the_last_one_drops_them(pc):
    one, pf_one = pc.load()
    two, pf_two = pc.load()
    _run(pc, one)
    _run(pc, two)
    assert pf_one.slots is pf_two.slots and pc.slots <= ss.MIN_SLOTS
    del one, pf_one
    gc.collect()
    assert ss._SHARED[0]() is pf_two.slots
    del two, pf_two
    gc.collect()
    assert ss._SHARED[0]() is None


def test_a_pc_that_locks_nothing_more_still_gets_the_weights(pc, monkeypatch):
    def refused(size):
        if pc.slots >= 1:
            raise RuntimeError("CUDA error: out of memory")
        pc.slots += 1
        return torch.empty(size, dtype = torch.uint8)

    monkeypatch.setattr(ss, "_page_locked", refused)
    pc.slow = True
    net, _pf = pc.load()
    _run(pc, net, 2)
    monkeypatch.setattr(ss, "_SHARED", [None])
    pc.slots = 9
    net, pf = pc.load()
    _run(pc, net, 2)
    assert pf.slots.count == 0


def test_a_copy_that_fails_leaves_the_next_picture_right(pc, monkeypatch):
    net, _pf = pc.load()
    _run(pc, net, 1)
    real, left = ss.StagingSlots._take, [5]

    def take(self, window):
        left[0] -= 1
        if left[0] == 0:
            raise torch.OutOfMemoryError("CUDA out of memory (simulated)")
        return real(self, window)

    monkeypatch.setattr(ss.StagingSlots, "_take", take)
    with torch.no_grad(), pytest.raises(torch.OutOfMemoryError):
        net(pc.x)
    _run(pc, net, 2)


def test_a_copy_that_fails_takes_no_slot_with_it(pc, monkeypatch):
    slots, src = ss.StagingSlots(), torch.randn(MIB // 4)
    upload = lambda: slots.upload(src, torch.device("cpu"), _Stream(), 3 * MIB)  # noqa: E731
    fine = torch.cuda.Event

    def fails():
        raise RuntimeError("CUDA error (simulated)")

    monkeypatch.setattr(torch.cuda, "Event", fails)
    for _ in range(5):
        with pytest.raises(RuntimeError):
            upload()
    assert slots.count == len(slots._free) + len(slots._busy) == 0
    monkeypatch.setattr(torch.cuda, "Event", fine)
    assert torch.equal(upload(), src) and slots.count == 1


def test_gguf_weights_keep_their_type(pc, monkeypatch):
    gguf = pytest.importorskip("gguf")
    from diffusers.quantizers.gguf.utils import GGUFParameter

    kind = gguf.GGMLQuantizationType.F16
    net, _pf = pc.load(lambda v: GGUFParameter(v.data, quant_type = kind))
    seen = []
    monkeypatch.setattr(_Block, "seen", seen)
    with torch.no_grad():
        net(pc.x)
    assert pc.slots and not [n for n in pc.own if n >= MIB]
    for (a, b), true in zip(seen, pc.whole.blocks):
        assert type(a) is GGUFParameter and a.quant_type is kind
        assert torch.equal(a.as_tensor(), true.a.weight)
        assert torch.equal(b.as_tensor(), true.b.weight)


def test_torchao_int8_weights_stay_whole(pc, monkeypatch):
    quant = pytest.importorskip("torchao.quantization")
    kind = getattr(quant, "Int8Tensor", None)
    if kind is None:
        pytest.skip("torchao without Int8Tensor")
    want = []

    def wrap(v):
        host = torch.nn.Linear(WIDTH, WIDTH, bias = False)
        host.weight = torch.nn.Parameter(v.data.clone(), requires_grad = False)
        quant.quantize_(host, quant.Int8WeightOnlyConfig(version = 2))
        want.append((host.weight.qdata.clone(), host.weight.scale.clone()))
        return torch.nn.Parameter(host.weight.data, requires_grad = False)

    net, _pf = pc.load(wrap)
    seen = []
    monkeypatch.setattr(_Block, "seen", seen)
    with torch.no_grad():
        net(pc.x)
    assert pc.slots and not [n for n in pc.own if n >= MIB]
    got = [w for pair in seen for w in pair]
    assert len(got) == len(want) and all(type(w) is kind for w in got)
    for w, (q, s) in zip(got, want):
        assert torch.equal(w.qdata, q) and torch.equal(w.scale, s)


def _cuda():
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.int8, torch.bool])
def test_a_card_receives_every_byte(dtype):
    _cuda()
    src = torch.randint(0, 2, (3, 11, (5 << 20) + 7)).to(dtype)
    slots, stream = ss.StagingSlots(), torch.cuda.Stream()
    with torch.cuda.stream(stream):
        out = slots.upload(src, torch.device("cuda"), stream, 0)
    stream.synchronize()
    assert torch.equal(out.cpu(), src) and slots.count <= ss.MIN_SLOTS
