# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys
import threading
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

# First: it hides an unusable xFormers before diffusers looks for it.
import core.inference.video as video_module  # noqa: E402
from core.inference import stop_pacing  # noqa: E402
from core.inference.video_families import VIDEO_CANCELLED_MSG  # noqa: E402

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import test_video_batch as wan  # noqa: E402
import test_video_batch_ltx25 as ltx  # noqa: E402
import test_video_stop_scope as scope  # noqa: E402

pytest.importorskip("diffusers")

saved = ltx.saved


def _family(name, monkeypatch):
    if name == "wan":
        wan._wan_classes()
        backend = wan._backend(monkeypatch)
        return backend, lambda vid: wan._solo(backend, "a red fox", 11, vid)
    if name == "hv15":
        backend = scope._tiny_hv15_backend(monkeypatch)
        return backend, lambda vid: wan._solo(backend, "a red fox", 11, vid)
    ltx._ltx2_modules()
    from core.inference import video_ltx25

    monkeypatch.setenv(video_ltx25.TWO_STAGE_ENV, "0")
    backend = ltx._backend(monkeypatch, [])
    return backend, lambda vid: ltx._solo(backend, "a red fox", 11, vid)


def _same(a, b):
    import numpy as np
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return bool(np.array_equal(np.asarray(a), np.asarray(b)))


def _blocks(pipe):
    denoiser = pipe.transformer
    return next(
        b for b in (getattr(denoiser, n, None) for n in stop_pacing._BLOCK_LISTS) if b is not None
    )


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("family", ["wan", "hv15", "ltx25"])
def test_a_stop_ends_the_step_before_its_next_block(monkeypatch, saved, family, enabled):  # noqa: F811
    monkeypatch.setenv("UNSLOTH_VIDEO_STOP", "1" if enabled else "0")
    backend, render = _family(family, monkeypatch)
    render("ref")
    reference = saved.pop("ref")[0]
    pipe = backend._state.pipe
    blocks = _blocks(pipe)
    if len(blocks) < 2:
        # Two passes of one block: the loop still ends before the second.
        blocks.append(blocks[0])
        render("ref")
        reference = saved.pop("ref")[0]
    ran, accepted = [], []
    account = video_module.current_account_id()

    def after_block(*_):
        ran.append(1)
        if len(ran) == 1:
            accepted.append(
                backend.cancel_generate(expected_video_id = "stopped", expected_account = account)
            )

    finished = []
    step = pipe.transformer.register_forward_hook(lambda *_: finished.append(1))
    handle = blocks[0].register_forward_hook(after_block)
    try:
        render("stopped")
    finally:
        handle.remove()
        step.remove()
    assert accepted == [True]
    assert "stopped" not in saved
    assert backend._gen.get("error") == VIDEO_CANCELLED_MSG
    assert (len(ran) == 1 and not finished) if enabled else finished
    assert type(blocks) is torch.nn.ModuleList

    render("next")
    assert _same(reference, saved["next"][0])


class _Denoiser(torch.nn.Module):
    def __init__(self, blocks = 6):
        super().__init__()
        self.blocks = torch.nn.ModuleList(torch.nn.Identity() for _ in range(blocks))

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x


class _Event:
    def __init__(self, polls):
        self.polls = polls

    def query(self):
        self.polls -= 1
        return self.polls < 0


def _unfinished(
    polls,
    passes = 1,
    **kw,
):
    events = []

    def record():
        events.append(_Event(polls))
        return events[-1]

    check = stop_pacing.paced_check(lambda: None, record, **kw)
    for _ in range(12 * passes):
        check()
    return sum(e.polls >= 0 for e in events)


def test_quick_blocks_queue_up_and_long_ones_do_not():
    assert _unfinished(2) == 1
    assert _unfinished(2, short_call_s = 10.0) > 3
    assert _unfinished(2, passes = 4, short_call_s = 10.0) == stop_pacing._MAX_QUEUED
    assert _unfinished(2, long_call_s = 0.0, short_call_s = 10.0) == 0
    # A device that is never behind says nothing about the length of its calls.
    assert _unfinished(0, short_call_s = 10.0) == 1


class _Card:
    """Blocks run one after another; the thread needs `prepare` seconds of its own for each of them."""

    def __init__(
        self,
        monkeypatch,
        prepare = 0.06,
    ):
        self.now = self.free = self.idle = self.longest_stop = 0.0
        self.prepare = prepare
        clock = types.SimpleNamespace(monotonic = lambda: self.now, sleep = self._sleep)
        monkeypatch.setattr(stop_pacing, "time", clock)

    def _sleep(self, seconds):
        self.now += seconds

    def record(self):
        done = self.free
        return types.SimpleNamespace(query = lambda: self.now >= done)

    def run(self, blocks):
        check = stop_pacing.paced_check(
            lambda: None, self.record, long_call_s = 0.5, short_call_s = 0.05
        )
        for seconds in blocks:
            check()
            self.longest_stop = max(self.longest_stop, self.free - self.now)
            self.now += self.prepare
            self.idle += max(0.0, self.now - self.free)
            self.free = max(self.free, self.now) + seconds
        return self


def test_one_slow_block_does_not_hold_back_the_rest_of_the_clip(monkeypatch):
    even = _Card(monkeypatch).run([0.25] * 100)
    slow = _Card(monkeypatch).run([0.25] * 10 + [1.0] + [0.25] * 89)
    # Two or three blocks may wait for the thread, not the 89 that follow.
    assert slow.idle - even.idle < 4 * 0.06


def test_blocks_that_are_all_slow_are_not_queued(monkeypatch):
    card = _Card(monkeypatch).run([0.8] * 40)
    # After the first ones a Stop never finds a second block waiting.
    late = _Card(monkeypatch).run([0.8] * 4)
    assert card.longest_stop == late.longest_stop <= 0.8
    assert card.idle > 30 * 0.06


def test_a_device_that_is_never_behind_is_looked_at_less_often_until_it_is():
    polls, events, stop = [0], [], [False]

    def record():
        events.append(_Event(polls[0]))
        return events[-1]

    def check():
        if stop[0]:
            raise stop_pacing.StopRequested()

    before = stop_pacing.paced_check(check, record, long_call_s = 0.0, short_call_s = 10.0)
    for _ in range(100):
        before()
    assert len(events) < 45
    stop[0] = True
    with pytest.raises(stop_pacing.StopRequested):
        before()
    stop[0], polls[0] = False, 2
    for _ in range(20):
        before()
    seen = len(events)
    for _ in range(10):
        before()
    assert len(events) == seen + 10 and sum(e.polls >= 0 for e in events) == 0


def test_other_threads_and_whole_compiled_denoisers_are_left_alone():
    stop = [False]

    def check():
        if stop[0]:
            raise stop_pacing.StopRequested()

    plain, whole = _Denoiser(), _Denoiser()
    whole._compiled_call_impl = whole._call_impl
    with stop_pacing.stop_between_blocks([plain, whole], check):
        assert type(whole.blocks) is torch.nn.ModuleList
        assert isinstance(plain.blocks, torch.nn.ModuleList)
        assert len(plain.blocks[1:3]) == 2
        stop[0] = True
        counted = []
        thread = threading.Thread(target = lambda: counted.append(len(list(plain.blocks))))
        thread.start()
        thread.join()
        assert counted == [6]
        with pytest.raises(stop_pacing.StopRequested):
            plain(torch.zeros(1))
    assert type(plain.blocks) is torch.nn.ModuleList


@pytest.mark.parametrize("error", [stop_pacing.StopRequested, torch.OutOfMemoryError])
def test_a_cut_step_leaves_no_block_on_the_card(monkeypatch, error):
    """Blocks left on the card count as used when the next clip is checked."""
    pytest.importorskip("diffusers", minversion = "0.42")
    import contextlib

    import test_h3_forward as h3
    from core.inference import diffusion_memory as dm
    from core.inference.video_minimax_h3_residency import _group_tensors
    from diffusers.hooks import group_offloading as go
    from test_h3_te_stop import _FakeBackend, _FakeStream

    denoiser = h3._model()
    denoiser.transformer_blocks.extend(h3._model().transformer_blocks)
    denoiser.requires_grad_(False)

    @contextlib.contextmanager
    def upload(self):
        yield {param: tensor.clone() for param, tensor in self.cpu_param_dict.items()}

    dm.install_group_offload_buffer_restore()
    monkeypatch.setattr(go.ModuleGroup, "_pinned_memory_tensors", upload)
    stream = _FakeStream()
    monkeypatch.setattr(go, "TorchDeviceBackend", lambda _device: _FakeBackend(stream))
    go._apply_group_offloading(
        denoiser,
        go.GroupOffloadingConfig(
            onload_device = torch.device("cpu"),
            offload_device = torch.device("cpu"),
            offload_type = go.GroupOffloadingType.BLOCK_LEVEL,
            num_blocks_per_group = 1,
            non_blocking = True,
            record_stream = False,
            low_cpu_mem_usage = True,
            stream = stream,
        ),
    )
    groups = dm._offload_groups(denoiser)

    def copied(group):
        return any(
            tensor.data_ptr() != group.cpu_param_dict[tensor].data_ptr()
            for tensor in _group_tensors(group)
            if tensor in group.cpu_param_dict
        )

    monkeypatch.setattr(stop_pacing, "_on_card", copied)  # This test's "card" is the CPU.

    def on_card():
        return [group for group in groups if copied(group)]

    # Hooks outside the loop's check make errors come from inside a block.
    def fail(*_):
        assert on_card()
        raise error("no room")

    expected = h3._run(denoiser, h3._enc(), steps = 1)
    assert not on_card()
    handle = denoiser.transformer_blocks[1].register_forward_hook(fail)
    with pytest.raises(error), stop_pacing.stop_between_blocks([denoiser], lambda: None):
        h3._run(denoiser, h3._enc(), steps = 1)
    handle.remove()
    assert not on_card()
    again = h3._run(denoiser, h3._enc(), steps = 1)
    h3._assert_same(expected, again)


@pytest.mark.parametrize("prefetched", [False, True])
def test_a_failed_render_only_touches_what_is_on_the_card(monkeypatch, prefetched):
    """Studio's prefetcher does not drive the top-level group."""
    from core.inference import diffusion_memory as dm

    class _Group:
        stream = None

        def __init__(self, module):
            self.modules, self.offloads = [module], 0

        def offload_(self):
            self.offloads += 1

    denoiser = _Denoiser()
    top, *blocks = groups = [_Group(torch.nn.Linear(1, 1)) for _ in range(3)]
    if prefetched:
        for group in blocks:
            group._unsloth_prefetcher = object()
    on_card = []
    monkeypatch.setattr(dm, "_offload_groups", lambda _module: groups)
    monkeypatch.setattr(stop_pacing, "_on_card", lambda group: group in on_card)
    with pytest.raises(ValueError), stop_pacing.stop_between_blocks([denoiser], lambda: None):
        raise ValueError("the text encoder failed")
    assert [g.offloads for g in groups] == [0, 0, 0]
    on_card += groups
    with pytest.raises(ValueError), stop_pacing.stop_between_blocks([denoiser], lambda: None):
        raise ValueError("a block failed")
    assert [g.offloads for g in groups] == ([1, 0, 0] if prefetched else [1, 1, 1])
    with stop_pacing.stop_between_blocks([denoiser], lambda: None):
        pass
    assert sum(g.offloads for g in groups) == (1 if prefetched else 3)


def test_on_card_reads_every_tensor_of_a_group():
    module = torch.nn.Linear(1, 1)
    group = types.SimpleNamespace(modules = [module], parameters = [], buffers = [])
    assert not stop_pacing._on_card(group)
    module.bias = torch.nn.Parameter(torch.empty(1, device = "meta"))
    assert stop_pacing._on_card(group)


def test_a_pipeline_that_replays_cuda_graphs_is_left_alone():
    denoiser = _Denoiser()
    pipe = types.SimpleNamespace(transformer = denoiser, _unsloth_cuda_graphs = (object(),))
    with video_module._step_stop(pipe, lambda: None):
        assert type(denoiser.blocks) is torch.nn.ModuleList
    pipe._unsloth_cuda_graphs = ()
    with video_module._step_stop(pipe, lambda: None):
        assert type(denoiser.blocks) is not torch.nn.ModuleList
