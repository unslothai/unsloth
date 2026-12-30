# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A request does not wait for weights that page-lock slowly: a clip waited 17 minutes for 11 GiB."""

import threading
import time
import types

import pytest

torch = pytest.importorskip("torch")

import core.inference.diffusion_memory as dm
from core.inference import host_huge_pages, numpy_huge_pages, pin_pace

MIB = 1 << 20


class _Clock:
    now = 100.0

    def __call__(self):
        return self.now


def _pace(
    owed_mib,
    mib_per_s,
    seconds,
    piece = 10,
):
    clock = _Clock()
    pace = pin_pace.PinPace(clock)
    pace.begin(owed_mib * MIB)
    end = clock.now + seconds
    while clock.now + piece / mib_per_s <= end:
        clock.now += piece / mib_per_s
        pace.note(piece * MIB)
    clock.now = end
    return clock, pace


def test_a_quick_pass_is_waited_for():
    _, pace = _pace(16 * 1024, 1300, 4)  # 11 GiB left: 8.6 s
    assert not pace.too_long(4, 15)


def test_a_crawling_pass_is_left_after_the_measurement():
    _, early = _pace(11 * 1024, 40, 2.5)
    assert not early.too_long(2.5, 15)
    _, pace = _pace(11 * 1024, 40, 3.1)
    assert pace.too_long(0, 15)
    assert not pace.too_long(0, None)


def test_a_pass_that_slows_down_is_noticed():
    clock, pace = _pace(20 * 1024, 1500, 6)
    assert not pace.too_long(6, 15)
    clock.now += 5.1
    pace.note(MIB)
    assert pace.too_long(0, 15)


def test_one_large_tensor_in_progress_is_not_a_standstill():
    clock, pace = _pace(6 * 1024, 1300, 0)
    with pace.copying(6 * 1024 * MIB):
        clock.now += 4
        assert not pace.too_long(4, 15)


def test_no_wait_passes_one_and_a_half_limits():
    clock, pace = _pace(2 * 1024, 200, 4)
    assert not pace.too_long(4, 15)
    assert pace.too_long(18, 15)


@pytest.mark.parametrize(
    "value,limit",
    [(None, 15), ("", 15), ("30", 30), ("0", None), ("off", None), ("x", 15), ("nan", None)],
)
def test_the_switch(monkeypatch, value, limit):
    monkeypatch.delenv(pin_pace.PIN_WAIT_ENV, raising = False)
    if value is not None:
        monkeypatch.setenv(pin_pace.PIN_WAIT_ENV, value)
    assert pin_pace.wait_limit_s() == limit


@pytest.fixture
def slow(monkeypatch):
    """Eight groups; a copy takes ``delay[0]`` seconds and gives a new tensor."""
    monkeypatch.setattr(pin_pace, "_MEASURE_S", 0.2)
    monkeypatch.setattr(pin_pace, "WAIT_S", 1.0)
    monkeypatch.delenv(pin_pace.PIN_WAIT_ENV, raising = False)
    monkeypatch.setattr(dm.sys, "platform", "linux")
    monkeypatch.setattr(dm, "_bump_placement_epoch", lambda: None)
    delay = [0.4]

    def pin_memory(t, *_a, **_k):
        time.sleep(delay[0])
        return t.clone()

    monkeypatch.setattr(torch.Tensor, "pin_memory", pin_memory)
    params = [
        torch.nn.Parameter(torch.full((64,), float(i)), requires_grad = False) for i in range(8)
    ]
    groups = [types.SimpleNamespace(cpu_param_dict = {p: p.data.clone()}) for p in params]
    pinner = dm._GroupPinner(torch.nn.Module(), groups, torch.device("cpu"))
    pipe = types.SimpleNamespace(**{dm._PENDING_PINS_ATTR: [pinner]})
    yield types.SimpleNamespace(pipe = pipe, pinner = pinner, groups = groups, params = params, delay = delay)
    delay[0] = 0
    pinner.stop(30)
    assert pinner.join(0)


def _copies(groups):
    return [next(iter(g.cpu_param_dict.values())) for g in groups]


def test_a_request_draws_with_what_is_pinned_and_the_rest_pins_after_it(slow):
    before = _copies(slow.groups)
    began = time.monotonic()
    dm.finish_background_pins(slow.pipe, limit = pin_pace.wait_limit_s())
    assert time.monotonic() - began < 1.6  # the whole pass: 3.2 s
    during = _copies(slow.groups)
    assert any(a is b for a, b in zip(before, during))
    for group in slow.groups:
        slow.pinner.wait(group)  # an onload
    time.sleep(1.0)
    assert all(a is b for a, b in zip(during, _copies(slow.groups)))
    slow.delay[0] = 0
    dm.resume_background_pins(slow.pipe)
    dm.finish_background_pins(slow.pipe)
    after = _copies(slow.groups)
    assert not any(a is b for a, b in zip(before, after))
    assert all(torch.equal(a, b) for a, b in zip(before, after))


def test_a_quick_pass_is_finished_before_the_render(slow):
    slow.delay[0] = 0.02
    before = _copies(slow.groups)
    dm.finish_background_pins(slow.pipe, limit = pin_pace.wait_limit_s())
    assert not any(a is b for a, b in zip(before, _copies(slow.groups)))


def test_a_picture_that_waits_per_block_stops_waiting_too(slow):
    began = time.monotonic()
    for group in slow.groups:
        slow.pinner.wait(group)
    assert time.monotonic() - began < 2.0
    assert slow.pinner.pace.paused


def test_the_waits_of_one_picture_add_up(slow, monkeypatch):
    monkeypatch.setattr(slow.pinner.pace, "rest_s", lambda: 0.9)  # always nearly done
    began = time.monotonic()
    for group in slow.groups:
        slow.pinner.wait(group)
    assert time.monotonic() - began < 1.6
    dm.resume_background_pins(slow.pipe)
    assert slow.pinner._request_waited_s == 0


def test_a_wait_without_a_limit_ends_with_the_pass(slow):
    slow.delay[0] = 0.15
    dm.finish_background_pins(slow.pipe)
    assert slow.pinner.join(0) and not slow.pinner.pace.paused


def test_weights_changed_during_the_pause_are_not_replaced_by_an_old_copy(slow):
    dm.finish_background_pins(slow.pipe, limit = pin_pace.wait_limit_s())
    last = slow.groups[-1]
    slow.pinner.settle(last)
    kept = _copies([last])[0]
    kept.fill_(99.0)
    slow.delay[0] = 0
    dm.resume_background_pins(slow.pipe)
    dm.finish_background_pins(slow.pipe)
    assert _copies([last])[0] is kept and bool((kept == 99).all())


def test_an_unload_ends_a_paused_pass(slow):
    dm.finish_background_pins(slow.pipe, limit = pin_pace.wait_limit_s())
    slow.delay[0] = 0
    dm.stop_background_pins(slow.pipe)
    assert slow.pinner.join(0)


def test_a_render_that_still_waits_cannot_pause_a_pass_that_ends(slow):
    slow.pinner.start()
    slow.pinner._stop.set()
    slow.pinner.pause()
    assert not slow.pinner.pace.paused
    assert slow.pinner.join(10)


def test_a_paused_pass_is_not_waited_for_again(slow):
    slow.pinner.start()
    slow.pinner.pause()
    assert dm.finish_background_pins(slow.pipe, limit = 15.0) < 1.0


def test_a_lora_reaches_a_weight_tied_across_a_pinned_and_a_paused_group(slow):
    tied = slow.params[0]
    host = slow.groups[0].cpu_param_dict[tied]
    slow.groups[-1].cpu_param_dict = {tied: host}
    slow.delay[0] = 0.1
    slow.pinner.wait(slow.groups[0])
    slow.pinner.pause()
    for group in slow.groups:
        slow.pinner.settle(group)
    held = [g.cpu_param_dict[tied] for g in (slow.groups[0], slow.groups[-1])]
    assert held[0] is not host and held[1] is host
    for copy in held:
        copy.fill_(99.0)
    slow.delay[0] = 0
    dm.resume_background_pins(slow.pipe)
    dm.finish_background_pins(slow.pipe)
    for group in (slow.groups[0], slow.groups[-1]):
        assert bool((group.cpu_param_dict[tied] == 99).all())


def test_a_load_does_not_leave_the_pass_paused(slow):
    dm.finish_encoder_pins_at_load(slow.pipe)
    assert not slow.pinner.join(0)
    assert not slow.pinner.pace.paused


def test_paused_pins_still_count_against_the_free_ram(slow, monkeypatch):
    monkeypatch.setattr(dm._GroupPinner, "outstanding_bytes", lambda _self: 3 << 30)
    assert dm.paused_pin_mib(slow.pipe) == 0
    slow.pinner.pause()
    slow.pinner.start()
    slow.pinner.pause()
    assert dm.paused_pin_mib(slow.pipe) == 3072


def test_an_h3_load_ends_block_pins_that_would_take_minutes(slow, monkeypatch):
    from core.inference.video_minimax_h3_residency import finish_block_pins

    monkeypatch.setattr(pin_pace, "WAIT_S", 0.3)
    slow.pinner.start()
    checks = []
    before = _copies(slow.groups)
    began = time.monotonic()
    finish_block_pins(slow.pinner, lambda: checks.append(1))
    assert time.monotonic() - began < 1.6 and checks and slow.pinner.join(0)
    assert any(a is b for a, b in zip(before, _copies(slow.groups)))
    assert all(e.is_set() for e in slow.pinner._done.values())


def test_an_h3_load_waits_for_quick_block_pins(slow):
    from core.inference.video_minimax_h3_residency import finish_block_pins

    slow.delay[0] = 0.05
    slow.pinner.start()
    before = _copies(slow.groups)
    finish_block_pins(slow.pinner, lambda: None)
    assert not any(a is b for a, b in zip(before, _copies(slow.groups)))


def _kept(
    monkeypatch,
    seconds,
    tensors = 8,
):
    monkeypatch.setattr(pin_pace, "_MEASURE_S", 0.2)
    monkeypatch.setattr(pin_pace, "WAIT_S", 1.0)
    monkeypatch.delenv(pin_pace.PIN_WAIT_ENV, raising = False)
    module = torch.nn.Module()
    host = {str(i): torch.zeros(256) for i in range(tensors)}
    state = module.__dict__[dm._KEEP_ATTR] = {"host": host, "buffer_host": {}}

    def pin(
        _module,
        host,
        *_a,
        stop = None,
        **_k,
    ):
        for t in host.values():
            if stop is not None and stop():
                return 0
            time.sleep(seconds)
            dm._note_pinned(stop, t.nbytes)
        return sum(t.nbytes for t in host.values())

    monkeypatch.setattr(dm, "_pin_host_weights", pin)
    monkeypatch.setattr(dm, "trim_host_heap_after_pin", lambda *_a, **_k: None)
    monkeypatch.setattr(dm, "_pin_budget_mib", lambda *_a, **_k: 64 << 10)
    return module, state


def test_a_whole_module_that_pins_slowly_on_first_use_is_tried_twice(monkeypatch):
    module, state = _kept(monkeypatch, 0.4)
    for tried in (False, True):
        began = time.monotonic()
        dm._pin_in_request(module, state)
        assert time.monotonic() - began < 1.6
        assert state["pin_tried"] is tried


def test_a_whole_module_that_pins_quickly_is_pinned(monkeypatch):
    module, state = _kept(monkeypatch, 0.01)
    dm._pin_in_request(module, state)
    assert state["pin_tried"] and "pin_slow" not in state


def test_the_first_use_leaves_a_slow_background_pass_of_whole_modules(monkeypatch):
    module, state = _kept(monkeypatch, 0.4)
    pinner = dm._ModulePinner([module], 0)
    pinner.start()
    began = time.monotonic()
    pinner.wait(module)
    dm._pin_in_request(module, state)  # as the same onload does next
    assert time.monotonic() - began < 2.0
    assert pinner.join(10) and not state["pin_tried"]


@pytest.fixture
def vmstat(monkeypatch):
    """[failed searches, large pages given]"""
    seen = [1000, 5000]
    monkeypatch.setattr(host_huge_pages.sys, "platform", "linux")
    monkeypatch.setattr(host_huge_pages, "_counters", lambda: seen[0] and tuple(seen))
    monkeypatch.setattr(host_huge_pages, "_since", None)
    monkeypatch.setattr(host_huge_pages, "_looked", 0.0)
    monkeypatch.setattr(host_huge_pages, "_off_until", 0.0)
    return seen


def _asks(clock, vmstat, seconds, failed, given):
    clock.now += seconds
    vmstat[0] += failed
    vmstat[1] += given
    return host_huge_pages.wanted(clock)


def test_large_pages_are_off_while_the_searches_for_them_fail(vmstat):
    clock = _Clock()
    assert _asks(clock, vmstat, 0, 0, 0)
    assert _asks(clock, vmstat, 0.5, 5, 0)
    assert not _asks(clock, vmstat, 0.5, 26, 0)
    assert not _asks(clock, vmstat, 30, 0, 0)
    assert _asks(clock, vmstat, 31, 0, 0)


def test_searches_that_take_long_count_too(vmstat):
    clock = _Clock()
    assert _asks(clock, vmstat, 0, 0, 0)
    assert _asks(clock, vmstat, 28, 12, 0)
    assert not _asks(clock, vmstat, 28, 12, 0)


def test_large_pages_stay_while_most_are_found(vmstat):
    clock = _Clock()
    for _ in range(20):
        assert _asks(clock, vmstat, 1, 20, 400)


def test_old_failures_of_other_programs_do_not_count(vmstat):
    clock = _Clock()
    assert _asks(clock, vmstat, 0, 0, 0)
    assert _asks(clock, vmstat, 3600, 500, 0)
    assert _asks(clock, vmstat, 1, 3, 100)


def test_a_kernel_without_the_counter_keeps_large_pages(vmstat):
    clock = _Clock()
    vmstat[0] = None
    for _ in range(3):
        clock.now += 1
        assert host_huge_pages.wanted(clock)


@pytest.mark.skipif(not hasattr(__import__("mmap"), "MADV_HUGEPAGE"), reason = "Linux only")
def test_a_page_locked_buffer_asks_first(monkeypatch):
    import mmap

    asked = []

    class Room(mmap.mmap):
        def madvise(self, option, *a):
            asked.append(option)

    monkeypatch.setattr(mmap, "mmap", Room)
    monkeypatch.setattr("utils.host_memory.free_mib", lambda: 64 << 10)
    for quick in (True, False):
        asked.clear()
        monkeypatch.setattr(host_huge_pages, "wanted", lambda: quick)
        room, private = dm._host_mapping(4 * MIB)
        assert private and (mmap.MADV_HUGEPAGE in asked) is quick


@pytest.mark.skipif(numpy_huge_pages._setter() is None, reason = "numpy without the switch")
def test_numpy_follows(monkeypatch):
    monkeypatch.setattr(numpy_huge_pages.sys, "platform", "linux")
    monkeypatch.delenv(numpy_huge_pages._NUMPY_ENV, raising = False)
    monkeypatch.delenv(numpy_huge_pages.NUMPY_HUGE_PAGES_ENV, raising = False)
    monkeypatch.setattr(numpy_huge_pages, "_previous", None)
    monkeypatch.setattr(numpy_huge_pages, "_available_share", lambda: 0.9)
    for quick in (False, True):
        monkeypatch.setattr(host_huge_pages, "wanted", lambda: quick)
        assert numpy_huge_pages.refresh() is not quick


def test_a_clip_uses_the_limit_and_lets_the_pins_go_on(monkeypatch):
    import ast
    import inspect
    import textwrap

    from core.inference import video

    tree = ast.parse(textwrap.dedent(inspect.getsource(video.VideoBackend.generate)))
    calls = [
        (n.func.id, [k.arg for k in n.keywords])
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    ]
    assert ("resume_background_pins", []) in calls
    assert any(name == "finish_background_pins" and "limit" in kw for name, kw in calls)
