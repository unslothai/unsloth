# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""An oversized request frees a resident text encoder that keeps a pinned host copy without a card-to-host copy, and
re-pins it at the next request instead of at the end of its own render. CPU only."""

from __future__ import annotations

import inspect
import types

import pytest

torch = pytest.importorskip("torch")

import core.inference.diffusion_memory as dm  # noqa: E402


@pytest.fixture(autouse = True)
def _no_windows_slabs(monkeypatch):
    """The slabs need a card; the tests about them switch them on."""
    monkeypatch.setenv(dm.BACKGROUND_PIN_SLABS_ENV, "0")


class _Group:
    def __init__(
        self,
        pinned: bool,
        dropped: bool = False,
    ):
        src = torch.zeros(4)
        if pinned:
            src = types.SimpleNamespace(is_pinned = lambda: True)
        self.cpu_param_dict = {} if dropped else {object(): src}
        if dropped:
            setattr(self, dm._HOST_DROPPED_ATTR, ["w"])


def _restore(
    groups,
    encoders_only = True,
    phase = False,
):
    module = types.SimpleNamespace()
    calls = []

    def restore():
        calls.append(1)

    restore.parts = [(module, frozenset(id(g) for g in groups))]
    restore.encoders_only = encoders_only
    restore.copied_before = True
    restore.released_mib = 15535
    return module, restore, calls


def _with_groups(monkeypatch, module, groups):
    monkeypatch.setattr(dm, "_offload_groups", lambda m: groups if m is module else [])


def test_pinned_encoder_copies_are_detected(monkeypatch):
    groups = [_Group(pinned = True), _Group(pinned = True)]
    module, restore, _ = _restore(groups)
    _with_groups(monkeypatch, module, groups)
    monkeypatch.setattr(torch, "Tensor", types.SimpleNamespace)
    assert dm.restore_reads_pinned_copies(restore)


def test_dropped_or_pageable_copies_or_denoiser_groups_restore_now(monkeypatch):
    for groups, encoders_only in (
        ([_Group(pinned = True), _Group(pinned = False, dropped = True)], True),
        ([_Group(pinned = False)], True),
        ([_Group(pinned = True)], False),
    ):
        module, restore, _ = _restore(groups, encoders_only = encoders_only)
        _with_groups(monkeypatch, module, groups)
        assert not dm.restore_reads_pinned_copies(restore)


def test_a_pinned_encoder_restore_is_held_for_the_next_request(monkeypatch):
    groups = [_Group(pinned = True)]
    module, restore, calls = _restore(groups)
    _with_groups(monkeypatch, module, groups)
    monkeypatch.setattr(dm, "restore_reads_pinned_copies", lambda r: r is restore)
    pipe = types.SimpleNamespace()
    assert dm.defer_resident_restore(pipe, restore)
    assert calls == []
    # the next request needs no release: the held restore runs at its guard, before the encode
    carried, extra = dm.take_deferred_restore(pipe, 0)
    assert carried is None and extra == 0 and calls == [1]
    # another oversized request keeps the encoder streamed and releases only the rest
    assert dm.defer_resident_restore(pipe, restore)
    carried, extra = dm.take_deferred_restore(pipe, 15535 + 100)
    assert carried is restore and extra == 100 and calls == [1]


def test_the_kill_switch_restores_at_the_end_of_the_request(monkeypatch):
    groups = [_Group(pinned = True)]
    module, restore, _ = _restore(groups)
    monkeypatch.setattr(dm, "restore_reads_pinned_copies", lambda r: True)
    monkeypatch.setenv(dm.KEEP_RESIDENT_ENCODER_PINS_ENV, "0")
    assert not dm.defer_resident_restore(types.SimpleNamespace(), restore)
    monkeypatch.delenv(dm.KEEP_RESIDENT_ENCODER_PINS_ENV)
    assert dm.defer_resident_restore(types.SimpleNamespace(), restore)


def test_the_load_still_drops_resident_copies_and_marks_the_idle_copy():
    src = inspect.getsource(dm)
    # the load path is unchanged (no pinning of resident groups during the load)
    assert "pipe, module, onload, logger, fast = True, byte_cap = cap, lazy_resident = True" in src
    # the idle copy follows the pin rule's answer (``_streamed_pin_plan`` within ``_pin_budget_mib``)
    assert "module._unsloth_idle_host_copy = bool(" in src
    assert "whole and keep_resident_encoder_pins_enabled()" in src
    assert 'ekwargs["low_cpu_mem_usage"] = not pin_streamed[1]' in src


class _Live:
    def __init__(self, mib):
        self.device = types.SimpleNamespace(type = "cuda")
        self.nbytes = mib << 20


class _Param:
    def __init__(self, mib):
        self.data = _Live(mib)


class _Res:
    def __init__(self, mib):
        self._unsloth_resident = True
        self._unsloth_resident_bytes = mib << 20
        self.param = _Param(mib)
        self.cpu_param_dict = {}
        setattr(self, dm._HOST_DROPPED_ATTR, [self.param])


def _copy_pipe(
    monkeypatch,
    groups,
    mark = True,
):
    encoder = types.SimpleNamespace(_unsloth_idle_host_copy = mark)
    monkeypatch.setattr(dm, "_offload_groups", lambda m: groups if m is encoder else [])
    monkeypatch.setattr(dm, "_pinned_memory_capped", lambda: False)
    monkeypatch.setattr(dm, "host_pinning_allowed", lambda device = None: True)
    monkeypatch.setattr(dm, "registered_pinned_empty", lambda nbytes, fill = None: object())
    copied = []

    def copy_into(self, lives, offsets, slab):
        # one piece per tensor; a request arriving pauses the copy until a quiet spell
        out = {}
        for key, live in lives.items():
            if not self._quiet():
                self.paused += 1
                if not self._wait_quiet():
                    return None
            out[key] = ("host", key)
            copied.append(key)
        return out

    monkeypatch.setattr(dm._BackgroundHostCopy, "_copy_into", copy_into)

    class _Pipe:
        components = {"text_encoder": encoder, "transformer": object()}

    return _Pipe(), copied


def _job(
    pipe,
    lock,
    busy = lambda: False,
):
    return dm._BackgroundHostCopy(pipe, [pipe.components["text_encoder"]], lock, busy, None)


def test_the_idle_copy_installs_one_pinned_group_at_a_time(monkeypatch):
    import threading

    groups = [_Res(200) for _ in range(3)]
    pipe, copied = _copy_pipe(monkeypatch, groups)
    monkeypatch.setattr(dm, "_pin_budget_mib", lambda: 10_000)
    job = _job(pipe, threading.Lock())
    for g in groups:
        assert job._next_group() is g and job._copy_group(g)
        assert getattr(g, dm._HOST_DROPPED_ATTR) is None and getattr(g, dm._PINNED_COPY_ATTR)
        assert g.cpu_param_dict[g.param] == ("host", id(g.param))
    assert job._next_group() is None and job.copied == 600 << 20
    assert (
        dm.cheap_encoder_release_mib(pipe) == 0
    )  # no _unsloth_resident_room on the stand-in encoder


def test_the_idle_copy_stops_at_the_pin_budget(monkeypatch):
    import threading

    groups = [_Res(200) for _ in range(2)]
    pipe, copied = _copy_pipe(monkeypatch, groups)
    budget = {"mib": 10_000}
    monkeypatch.setattr(dm, "_pin_budget_mib", lambda: budget["mib"])
    job = _job(pipe, threading.Lock())
    assert job._copy_group(groups[0])
    budget["mib"] = 100  # host RAM filled up: the next group would pass the budget
    assert not job._copy_group(groups[1])
    assert getattr(groups[1], dm._HOST_DROPPED_ATTR) and len(copied) == 1


def test_a_group_streamed_meanwhile_keeps_the_release_s_own_copy(monkeypatch):
    import threading

    groups = [_Res(200)]
    pipe, _ = _copy_pipe(monkeypatch, groups)
    monkeypatch.setattr(dm, "_pin_budget_mib", lambda: 10_000)
    job = _job(pipe, threading.Lock())
    inner = dm._BackgroundHostCopy._copy_into

    def released_meanwhile(self, lives, offsets, slab):
        out = inner(self, lives, offsets, slab)
        groups[
            0
        ]._unsloth_resident = (
            False  # a release streamed it (and rebuilt its copy) while the copy ran
        )
        setattr(groups[0], dm._HOST_DROPPED_ATTR, None)
        groups[0].cpu_param_dict = {groups[0].param: "rebuilt"}
        return out

    monkeypatch.setattr(dm._BackgroundHostCopy, "_copy_into", released_meanwhile)
    assert job._copy_group(groups[0])
    assert groups[0].cpu_param_dict[groups[0].param] == "rebuilt"


def test_the_idle_copy_pauses_for_a_request_and_never_takes_the_lock_to_copy(monkeypatch):
    import threading
    import time

    groups = [_Res(200) for _ in range(2)]
    pipe, copied = _copy_pipe(monkeypatch, groups)
    monkeypatch.setattr(dm, "_pin_budget_mib", lambda: 10_000)
    busy = {"on": True}
    lock = threading.Lock()
    assert dm.start_host_copy_build(pipe, lock = lock, busy = lambda: busy["on"], logger = None)
    # started once per load
    assert not dm.start_host_copy_build(pipe, lock = lock, busy = lambda: False, logger = None)
    time.sleep(0.6)
    assert copied == []  # a request is queued or running
    busy["on"] = False
    with lock:
        time.sleep(0.6)
        assert copied == []  # a render holds the generation lock: no copy starts beside it
    job = getattr(pipe, dm._BG_HOST_COPY_ATTR)
    job.thread.join(5)
    assert len(copied) == 2 and all(getattr(g, dm._PINNED_COPY_ATTR, False) for g in groups)
    dm.drop_host_copy_build(pipe, timeout = 1)
    assert getattr(pipe, dm._BG_HOST_COPY_ATTR) is None


def test_no_idle_copy_without_the_mark_or_with_the_kill_switch(monkeypatch):
    import threading

    pipe, _ = _copy_pipe(monkeypatch, [_Res(200)], mark = False)
    assert not dm.start_host_copy_build(pipe, lock = threading.Lock(), busy = lambda: False)
    pipe, _ = _copy_pipe(monkeypatch, [_Res(200)])
    monkeypatch.setenv(dm.KEEP_RESIDENT_ENCODER_PINS_ENV, "0")
    assert not dm.start_host_copy_build(pipe, lock = threading.Lock(), busy = lambda: False)


def test_groups_the_load_pinned_count_as_copied(monkeypatch):
    load_pinned = _Res(100)
    setattr(load_pinned, dm._HOST_DROPPED_ATTR, None)
    load_pinned.cpu_param_dict = {object(): types.SimpleNamespace(is_pinned = lambda: True)}
    monkeypatch.setattr(torch, "Tensor", types.SimpleNamespace)
    assert dm._group_holds_pinned_copy(load_pinned)
    pageable = _Res(100)
    setattr(pageable, dm._HOST_DROPPED_ATTR, None)
    pageable.cpu_param_dict = {object(): types.SimpleNamespace(is_pinned = lambda: False)}
    assert not dm._group_holds_pinned_copy(pageable)
    assert not dm._group_holds_pinned_copy(_Res(100))  # dropped


def test_a_fully_copied_encoder_frees_whole_for_an_oversized_request(monkeypatch):
    groups = [_Res(200), _Res(300)]
    pipe, _ = _copy_pipe(monkeypatch, groups)
    pipe.components["text_encoder"]._unsloth_resident_room = 500
    assert (
        dm.cheap_encoder_release_mib(pipe) == 0
    )  # not copied yet: release only what the request needs
    for g in groups:
        setattr(g, dm._HOST_DROPPED_ATTR, None)
        setattr(g, dm._PINNED_COPY_ATTR, True)
    assert dm.cheap_encoder_release_mib(pipe) == 500
    # a pageable copy: a later re-pin would cost the request
    setattr(groups[1], dm._PINNED_COPY_ATTR, False)
    groups[1].cpu_param_dict = {groups[1].param: types.SimpleNamespace(is_pinned = lambda: False)}
    assert dm.cheap_encoder_release_mib(pipe) == 0
    setattr(groups[1], dm._PINNED_COPY_ATTR, True)
    monkeypatch.setenv(dm.KEEP_RESIDENT_ENCODER_PINS_ENV, "0")
    assert dm.cheap_encoder_release_mib(pipe) == 0


def test_the_guard_releases_the_whole_copied_encoder():
    import core.inference.diffusion as dif
    src = inspect.getsource(dif)
    assert "extra_mib = max(int(extra_mib), cheap_encoder_release_mib(state.pipe))" in src


def test_a_held_pinned_restore_re_pins_on_idle_time_and_stops_at_the_next_guard(monkeypatch):
    import threading

    started = []

    class _Job:
        def __init__(self, pipe, parts, lock, busy, logger):
            self.pending = list(parts)
            self.stop = threading.Event()
            self.thread = types.SimpleNamespace(start = lambda: started.append(self))

    monkeypatch.setattr(dm, "_BackgroundRestore", _Job)
    monkeypatch.setattr(dm, "restore_reads_pinned_copies", lambda r: True)
    groups = [_Group(pinned = True)]
    module, restore, calls = _restore(groups)
    pipe = types.SimpleNamespace()
    # no generation lock handed over: held for the next guard only
    assert dm.defer_resident_restore(pipe, restore)
    assert started == []
    dm.take_deferred_restore(pipe, 0)
    assert calls == [1]
    # with the lock: an idle re-pin starts at once, the held restore stays for whatever it leaves
    assert dm.defer_resident_restore(pipe, restore, lock = threading.Lock(), busy = lambda: False)
    assert len(started) == 1 and getattr(pipe, dm._IDLE_RESTORE_ATTR) is started[0]
    carried, extra = dm.take_deferred_restore(pipe, 0)
    assert started[0].stop.is_set() and getattr(pipe, dm._IDLE_RESTORE_ATTR) is None
    assert carried is None and extra == 0 and calls == [1, 1]
    # the kill switch for the #21515 re-pin also keeps this one off
    monkeypatch.setenv(dm.TE_BACKGROUND_RESTORE_ENV, "0")
    assert dm.defer_resident_restore(pipe, restore, lock = threading.Lock(), busy = lambda: False)
    assert len(started) == 1


def test_a_release_that_copied_back_from_the_card_restores_at_the_end_of_its_request(monkeypatch):
    """Before the idle copy finished, an oversized request takes main's path exactly: it restores before it returns."""
    groups = [_Group(pinned = True)]
    module, restore, calls = _restore(groups)
    monkeypatch.setattr(dm, "restore_reads_pinned_copies", lambda r: True)
    restore.copied_before = False
    assert not dm.defer_resident_restore(types.SimpleNamespace(), restore)
    restore.copied_before = True
    assert dm.defer_resident_restore(types.SimpleNamespace(), restore)


def test_the_release_records_whether_every_copy_existed_before_it():
    src = inspect.getsource(dm.release_resident_groups)
    assert "copied_before = not any(getattr(m, _HOST_DROPPED_ATTR, None) for m in pending)" in src
    assert "restore.copied_before = copied_before" in src


def test_a_weightless_group_counts_as_copied():
    """Leaf-level offload leaves a remainder group with no weights: it must not keep the encoder from freeing whole."""
    empty = types.SimpleNamespace(cpu_param_dict = {})
    assert dm._group_holds_pinned_copy(empty)
    assert not dm._group_holds_pinned_copy(types.SimpleNamespace(cpu_param_dict = None))


def test_one_quiet_spell_covers_consecutive_groups(monkeypatch):
    """Each group must not wait out a fresh quiet spell: 576 leaf groups x 0.25 s left the copy at ~18 MiB/s."""
    import threading
    import time

    groups = [_Res(1) for _ in range(40)]
    pipe, copied = _copy_pipe(monkeypatch, groups)
    monkeypatch.setattr(dm, "_pin_budget_mib", lambda: 10_000)
    assert dm.start_host_copy_build(pipe, lock = threading.Lock(), busy = lambda: False, logger = None)
    t0 = time.monotonic()
    getattr(pipe, dm._BG_HOST_COPY_ATTR).thread.join(5)
    assert len(copied) == 40
    assert time.monotonic() - t0 < 40 * dm._BG_RESTORE_QUIET_S / 2


def test_a_request_mid_group_drops_the_device_refs_and_the_group_restarts(monkeypatch):
    """A paused copy must not keep a group's device weights alive while a release frees them for the request."""
    import contextlib
    import gc
    import threading
    import weakref

    import core.inference.diffusion_cuda_graph as cg

    class _Stream:
        def synchronize(self):
            pass

        def wait_stream(self, other):
            pass

    monkeypatch.setattr(torch.cuda, "Stream", lambda device = None: _Stream())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device = None: None)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    monkeypatch.setattr(cg, "hold_off_capture", lambda: contextlib.nullcontext(True))
    monkeypatch.setattr(dm, "_BG_HOST_COPY_PIECE_MIB", 1)
    live = torch.arange(3 << 18, dtype = torch.float32)  # 3 MiB: three pieces
    slab = torch.empty(live.nbytes, dtype = torch.uint8)
    busy = {"calls": 0}

    def quiet(self):
        busy["calls"] += 1
        return busy["calls"] < 2  # a request arrives after the first piece

    monkeypatch.setattr(dm._BackgroundHostCopy, "_quiet", quiet)

    class _Pipe:
        components = {}

    pipe = _Pipe()
    job = dm._BackgroundHostCopy(pipe, [], threading.Lock(), lambda: True, None)
    lives = {1: live}
    assert job._copy_into(lives, {1: 0}, slab) is dm._COPY_RETRY and job.paused == 1
    ref = weakref.ref(live)
    del live, lives
    gc.collect()
    assert ref() is None  # nothing in the job still holds the device tensor
    busy["calls"] = -10
    live = torch.arange(3 << 18, dtype = torch.float32)
    hosts = job._copy_into({1: live}, {1: 0}, slab)
    assert torch.equal(hosts[1], live)


class _IdleJob:
    def __init__(self, restored_mib = 0):
        import threading

        self.stop = threading.Event()
        self.pending = ["module"]
        self.restored_mib = restored_mib
        self.joined = []
        self.thread = types.SimpleNamespace(
            is_alive = lambda: True, join = lambda timeout = None: self.joined.append(timeout)
        )


def test_groups_the_idle_re_pin_brought_back_are_not_counted_as_streamed():
    """A held 15535 MiB restore whose idle re-pin brought 10000 MiB back: a request releasing 15400 MiB must not
    carry it as if all 15535 MiB were still streamed (it would release nothing and run beside the re-pinned groups)."""
    calls = []

    def held():
        calls.append(1)

    held.released_mib = 15535
    pipe = types.SimpleNamespace()
    setattr(pipe, dm.DEFERRED_RESTORE_ATTR, held)
    job = _IdleJob(restored_mib = 10000)
    setattr(pipe, dm._IDLE_RESTORE_ATTR, job)
    carried, extra = dm.take_deferred_restore(pipe, 15400)
    assert job.stop.is_set() and carried is held and extra == 15400 - 5535 and calls == []


def test_a_lend_and_the_teardown_stop_the_idle_re_pin():
    pipe = types.SimpleNamespace()
    job = _IdleJob()
    setattr(pipe, dm._IDLE_RESTORE_ATTR, job)
    dm.pause_background_restore(pipe)
    assert job.stop.is_set() and getattr(pipe, dm._IDLE_RESTORE_ATTR) is None and job.joined == []
    job = _IdleJob()
    setattr(pipe, dm._IDLE_RESTORE_ATTR, job)
    dm.stop_background_pins(pipe, timeout = 5.0)
    assert job.stop.is_set() and job.pending == [] and job.joined == [5.0]


def test_a_group_released_after_it_was_picked_is_skipped_not_fatal(monkeypatch):
    import threading

    groups = [_Res(200), _Res(200)]
    pipe, copied = _copy_pipe(monkeypatch, groups)
    monkeypatch.setattr(dm, "_pin_budget_mib", lambda: 10_000)
    job = _job(pipe, threading.Lock())
    picked = job._next_group()
    picked._unsloth_resident = False  # a release won the race between the pick and the copy
    setattr(picked, dm._HOST_DROPPED_ATTR, None)
    assert job._copy_group(picked) and copied == []
    assert job._next_group() is groups[1] and job._copy_group(groups[1]) and len(copied) == 1


def test_a_finished_copy_waiting_to_install_holds_no_device_refs(monkeypatch):
    """A request that takes the lock after the last piece must still free the group's memory when it releases it."""
    import gc
    import threading
    import weakref

    live = torch.zeros(4)
    live_ref = weakref.ref(live)
    param = types.SimpleNamespace(data = live)
    group = _Res(1)
    group.param = param
    setattr(group, dm._HOST_DROPPED_ATTR, [param])
    pipe, _ = _copy_pipe(monkeypatch, [group])
    monkeypatch.setattr(dm, "_pin_budget_mib", lambda: 10_000)
    monkeypatch.setattr(
        type(live), "device", property(lambda self: types.SimpleNamespace(type = "cuda"))
    )
    lock = threading.Lock()
    lock.acquire()  # the request holds the lock while the copy finishes
    job = _job(pipe, lock)
    seen = {}

    def wait_quiet():
        param.data = None  # the request's release moves the weights off the card
        gc.collect()
        seen["alive"] = live_ref() is not None
        return False

    monkeypatch.setattr(job, "_wait_quiet", wait_quiet)
    del live
    assert not job._copy_group(group)
    assert seen == {"alive": False}


def test_a_chained_restore_keeps_the_pinned_copy_marker_and_a_carry_counts_what_is_still_streamed():
    first = lambda: None  # noqa: E731
    second = lambda: None  # noqa: E731
    first.copied_before, second.copied_before = True, True
    assert dm.chained_restore(first, second).copied_before
    second.copied_before = False
    assert not dm.chained_restore(first, second).copied_before

    def held():
        pass

    held.released_mib = 15000
    pipe = types.SimpleNamespace()
    setattr(pipe, dm.DEFERRED_RESTORE_ATTR, held)
    setattr(pipe, dm._IDLE_RESTORE_ATTR, _IdleJob(restored_mib = 10000))
    carried, extra = dm.take_deferred_restore(pipe, 5000)
    assert carried is held and extra == 0 and held.released_mib == 5000
    setattr(pipe, dm.DEFERRED_RESTORE_ATTR, held)
    setattr(pipe, dm._IDLE_RESTORE_ATTR, _IdleJob(restored_mib = 5000))
    carried, extra = dm.take_deferred_restore(pipe, 10000)
    assert carried is held and extra == 10000


def test_a_lend_that_stops_the_idle_re_pin_keeps_its_progress_for_the_next_guard():
    """15000 MiB released, 10000 re-pinned, then a lend pauses the job: the next guard sees 5000 MiB streamed."""

    def held():
        pass

    held.released_mib = 15000
    pipe = types.SimpleNamespace()
    setattr(pipe, dm.DEFERRED_RESTORE_ATTR, held)
    setattr(pipe, dm._IDLE_RESTORE_ATTR, _IdleJob(restored_mib = 10000))
    dm.pause_background_restore(pipe)
    assert held.released_mib == 5000
    carried, extra = dm.take_deferred_restore(pipe, 15000)
    assert carried is held and extra == 10000


def _fake_copy_streams(monkeypatch, held):
    import contextlib

    import core.inference.diffusion_cuda_graph as cg

    syncs = []

    class _Stream:
        def synchronize(self):
            syncs.append(held["on"])

        def wait_stream(self, other):
            pass

    @contextlib.contextmanager
    def hold():
        held["on"] = True
        try:
            yield True
        finally:
            held["on"] = False

    monkeypatch.setattr(torch.cuda, "Stream", lambda device = None: _Stream())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device = None: None)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    monkeypatch.setattr(cg, "hold_off_capture", hold)
    monkeypatch.setattr(dm, "_BG_HOST_COPY_PIECE_MIB", 1)
    return syncs


def test_every_piece_finishes_before_its_capture_hold_ends(monkeypatch):
    import threading

    held = {"on": False}
    syncs = _fake_copy_streams(monkeypatch, held)

    class _Pipe:
        components = {}

    job = dm._BackgroundHostCopy(_Pipe(), [], threading.Lock(), lambda: False, None)
    live = torch.arange(3 << 18, dtype = torch.float32)  # three pieces
    slab = torch.empty(live.nbytes, dtype = torch.uint8)
    hosts = job._copy_into({1: live}, {1: 0}, slab)
    assert torch.equal(hosts[1], live)
    assert syncs == [True, True, True]
    syncs.clear()
    calls = {"n": 0}

    def quiet(self):
        calls["n"] += 1
        return calls["n"] < 2

    monkeypatch.setattr(dm._BackgroundHostCopy, "_quiet", quiet)
    assert job._copy_into({1: live}, {1: 0}, slab) is dm._COPY_RETRY
    assert syncs == [True]


def test_windows_packs_the_idle_copies_and_reuses_an_interrupted_group_s_room(monkeypatch):
    import threading

    import core.inference.diffusion_pinned_arena as arena

    groups = [_Res(3) for _ in range(4)]
    pipe, _ = _copy_pipe(monkeypatch, groups)
    monkeypatch.setattr(dm, "_pin_budget_mib", lambda: 10_000)
    monkeypatch.setattr(dm, "registered_pinned_empty", lambda nbytes, fill = None: None)
    held = {"on": False}
    _fake_copy_streams(monkeypatch, held)
    slabs = []

    def alloc(nbytes):
        assert held["on"]  # never beside a recording
        slabs.append(torch.empty(nbytes, dtype = torch.uint8))
        return slabs[-1]

    monkeypatch.setattr(arena, "_alloc_slab", alloc)
    rooms = []

    def copy_into(self, lives, offsets, slab):
        rooms.append(slab.data_ptr())
        return dm._COPY_RETRY if len(rooms) == 2 else dict.fromkeys(lives, slab)

    monkeypatch.setattr(dm._BackgroundHostCopy, "_copy_into", copy_into)
    job = _job(pipe, threading.Lock())
    monkeypatch.setattr(dm, "_encoder_slab_pins", lambda: False)
    assert not job._copy_group(groups[0])  # Linux without a registered pin: the job stops
    monkeypatch.setattr(dm, "_encoder_slab_pins", lambda: True)
    monkeypatch.setattr(arena, "EXACT_SLAB_BYTES", 16 << 20)
    job._run()
    assert len(rooms) == 5 and rooms[1] == rooms[2]
    assert len(slabs) == 1  # 4 x 3 MiB in one 16 MiB slab
    assert all(getattr(g, dm._PINNED_COPY_ATTR) for g in groups)
    assert job.arena is None


def _slab_job(
    monkeypatch,
    groups,
    budgets,
    slab_mib = 16,
):
    """An idle copy job on native Windows; ``budgets``: the pin budget each group reads, in MiB."""
    import threading

    import core.inference.diffusion_pinned_arena as arena

    pipe, _ = _copy_pipe(monkeypatch, groups)
    left = list(budgets)
    monkeypatch.setattr(dm, "_pin_budget_mib", lambda: left.pop(0) if len(left) > 1 else left[0])
    monkeypatch.setattr(dm, "registered_pinned_empty", lambda nbytes, fill = None: None)
    monkeypatch.setattr(dm, "_encoder_slab_pins", lambda: True)
    monkeypatch.setattr(arena, "EXACT_SLAB_BYTES", slab_mib << 20)
    _fake_copy_streams(monkeypatch, {"on": False})
    slabs, released = [], []

    def alloc(nbytes):
        slabs.append(int(nbytes) >> 20)
        return torch.empty(nbytes, dtype = torch.uint8)

    monkeypatch.setattr(arena, "_alloc_slab", alloc)
    monkeypatch.setattr(dm, "release_pinned_host_memory", lambda: released.append(True))
    monkeypatch.setattr(
        dm._BackgroundHostCopy,
        "_copy_into",
        lambda self, lives, offsets, slab: dict.fromkeys(lives, slab),
    )
    job = _job(pipe, threading.Lock())
    job.keep = pipe  # the job itself holds only a weak reference
    return job, slabs, released


@pytest.mark.parametrize(
    "budgets, copied, slabs",
    [
        ([10], 0, []),  # 3 MiB fit, the 16 MiB slab they need does not
        ([16, 2], 1, [16]),  # another program took RAM: the slab's free room is not used either
        ([16], 4, [16]),
    ],
)
def test_the_idle_copy_is_priced_at_the_slabs_it_locks(monkeypatch, budgets, copied, slabs):
    groups = [_Res(3) for _ in range(4)]
    job, seen, released = _slab_job(monkeypatch, groups, budgets)
    job._run()
    assert seen == slabs and released == []
    assert sum(bool(getattr(g, dm._PINNED_COPY_ATTR, False)) for g in groups) == copied
    assert all(getattr(g, dm._HOST_DROPPED_ATTR) for g in groups[copied:])


def test_a_stopped_idle_copy_returns_the_room_it_did_not_use(monkeypatch):
    groups = [_Res(3) for _ in range(2)]
    job, slabs, released = _slab_job(monkeypatch, groups, [100])

    def interrupted(self, lives, offsets, slab):
        self.stop.set()
        return dm._COPY_RETRY

    monkeypatch.setattr(dm._BackgroundHostCopy, "_copy_into", interrupted)
    job._run()
    assert slabs == [16] and released == [True] and job.arena is None
    assert all(getattr(g, dm._HOST_DROPPED_ATTR) for g in groups)


def test_returned_room_serves_a_smaller_request_first(monkeypatch):
    import core.inference.diffusion_pinned_arena as pa

    monkeypatch.setattr(pa, "_alloc_slab", lambda n: torch.empty(n, dtype = torch.uint8))
    arena = pa.PinnedArena(slab_bytes = 1 << 20)
    arena.empty(1000)
    room = arena.empty(2000)
    arena.give_back(room)
    assert arena.has_returned_room and arena.growth(1500) == 0
    assert arena.empty(1500).data_ptr() == room.data_ptr() and not arena.has_returned_room
    assert arena.growth(3 << 20) == 4 << 20


def test_an_uninstalled_slab_is_dropped_with_captures_held_off(monkeypatch):
    import threading

    import core.inference.diffusion_cuda_graph as cg

    groups = [_Res(1)]
    pipe, _ = _copy_pipe(monkeypatch, groups)
    monkeypatch.setattr(dm, "_pin_budget_mib", lambda: 10_000)
    finalized = []

    class _Slab:
        def __del__(self):
            finalized.append((cg._CAPTURE_DEPTH, cg._OUTSIDE_LOCAL.lock_held))

    monkeypatch.setattr(dm, "registered_pinned_empty", lambda nbytes, fill = None: _Slab())

    def end_capture():
        with cg._CAPTURE_IDLE:
            cg._CAPTURE_DEPTH -= 1
            cg._CAPTURE_IDLE.notify_all()

    def copy_into(self, lives, offsets, slab):
        with cg._CAPTURE_IDLE:
            cg._CAPTURE_DEPTH += 1
        threading.Timer(0.3, end_capture).start()
        self.paused += 1
        return dm._COPY_RETRY

    monkeypatch.setattr(dm._BackgroundHostCopy, "_copy_into", copy_into)
    job = _job(pipe, threading.Lock())
    try:
        assert job._copy_group(groups[0])
    finally:
        deadline = __import__("time").monotonic() + 2
        while cg._CAPTURE_DEPTH and __import__("time").monotonic() < deadline:
            __import__("time").sleep(0.01)
    assert finalized == [(0, 1)]  # after the recording, under the capture hold
    assert getattr(groups[0], dm._HOST_DROPPED_ATTR)


def test_a_request_during_slab_registration_frees_the_group_s_device_memory(monkeypatch):
    import gc
    import threading
    import weakref

    live = torch.zeros(4)
    live_ref = weakref.ref(live)
    param = types.SimpleNamespace(data = live)
    group = _Res(1)
    group.param = param
    setattr(group, dm._HOST_DROPPED_ATTR, [param])
    pipe, copied = _copy_pipe(monkeypatch, [group])
    monkeypatch.setattr(dm, "_pin_budget_mib", lambda: 10_000)
    monkeypatch.setattr(
        type(live), "device", property(lambda self: types.SimpleNamespace(type = "cuda"))
    )
    seen = {}

    def register(nbytes, fill = None):
        param.data = None
        group._unsloth_resident = False
        gc.collect()
        seen["alive"] = live_ref() is not None
        return object()

    monkeypatch.setattr(dm, "registered_pinned_empty", register)
    job = _job(pipe, threading.Lock())
    del live
    assert job._copy_group(group) and copied == []
    assert seen == {"alive": False}
