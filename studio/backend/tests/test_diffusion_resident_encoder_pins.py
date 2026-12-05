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


class _Res:
    def __init__(self, mib):
        self._unsloth_resident = True
        self._unsloth_resident_bytes = mib << 20
        setattr(self, dm._HOST_DROPPED_ATTR, ["w"])


def _copy_pipe(
    monkeypatch,
    groups,
    mark = True,
):
    encoder = types.SimpleNamespace(_unsloth_idle_host_copy = mark)
    monkeypatch.setattr(dm, "_offload_groups", lambda m: groups if m is encoder else [])
    copied = []

    def rebuild(chunk):
        for g in chunk:
            setattr(g, dm._HOST_DROPPED_ATTR, None)
            setattr(g, dm._PINNED_COPY_ATTR, True)
            copied.append(g)
        return sum(g._unsloth_resident_bytes for g in chunk)

    monkeypatch.setattr(dm, "rebuild_dropped_host_copies", rebuild)
    monkeypatch.setattr(dm, "_pinned_memory_capped", lambda: False)

    class _Pipe:
        components = {"text_encoder": encoder, "transformer": object()}

    return _Pipe(), copied


def test_the_idle_copy_builds_chunk_by_chunk_within_the_pin_budget(monkeypatch):
    import threading

    groups = [_Res(200) for _ in range(5)]
    pipe, copied = _copy_pipe(monkeypatch, groups)
    monkeypatch.setattr(dm, "_pin_budget_mib", lambda: 10_000)
    job = dm._BackgroundHostCopy(
        pipe, [pipe.components["text_encoder"]], threading.Lock(), lambda: False, None
    )
    assert len(job._next_chunk()) == 2  # 256 MiB chunks: 200 + 200
    while job._chunk():
        pass
    assert copied == groups and job.copied == 1000 << 20
    assert dm.restore_reads_pinned_copies is not None and not job.stop.is_set()


def test_the_idle_copy_stops_at_the_pin_budget(monkeypatch):
    import threading

    groups = [_Res(200) for _ in range(4)]
    pipe, copied = _copy_pipe(monkeypatch, groups)
    budget = {"mib": 10_000}
    monkeypatch.setattr(dm, "_pin_budget_mib", lambda: budget["mib"])
    job = dm._BackgroundHostCopy(
        pipe, [pipe.components["text_encoder"]], threading.Lock(), lambda: False, None
    )
    assert job._chunk()
    budget["mib"] = 100  # host RAM filled up: the next chunk would pass the budget
    assert not job._chunk() and job.stop.is_set()
    assert copied == groups[:2]


def test_the_idle_copy_never_runs_beside_a_request(monkeypatch):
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
    assert copied == []  # a request is in flight
    busy["on"] = False
    with lock:
        time.sleep(0.6)
        assert copied == []  # the generation lock is held
    job = getattr(pipe, dm._BG_HOST_COPY_ATTR)
    job.thread.join(5)
    assert copied == groups
    dm.drop_host_copy_build(pipe, timeout = 1)
    assert getattr(pipe, dm._BG_HOST_COPY_ATTR) is None


def test_no_idle_copy_without_the_mark_or_with_the_kill_switch(monkeypatch):
    import threading

    pipe, _ = _copy_pipe(monkeypatch, [_Res(200)], mark = False)
    assert not dm.start_host_copy_build(pipe, lock = threading.Lock(), busy = lambda: False)
    pipe, _ = _copy_pipe(monkeypatch, [_Res(200)])
    monkeypatch.setenv(dm.KEEP_RESIDENT_ENCODER_PINS_ENV, "0")
    assert not dm.start_host_copy_build(pipe, lock = threading.Lock(), busy = lambda: False)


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
    setattr(
        groups[1], dm._PINNED_COPY_ATTR, False
    )  # a pageable copy: a later re-pin would cost the request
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
