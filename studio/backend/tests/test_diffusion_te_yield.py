# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Qwen-Image-2.1(-Turbo) at 16 GiB keeps ~3.4 GB of its text encoder resident for text-to-image; an edit yields it.

The yield must cost the edit nothing over a load that streams the encoder: the resident groups keep a pinned host copy
(no copy back from the card at the edit), and they come back between requests on a background thread, a chunk per turn
of the generation lock, never on a request's path."""

from __future__ import annotations

import pathlib
import threading
import time
import types

import pytest

torch = pytest.importorskip("torch")

import core.inference.diffusion_memory as dm  # noqa: E402

_BACKEND = pathlib.Path(__file__).resolve().parents[1]


def test_this_tree_is_imported():
    assert pathlib.Path(dm.__file__).resolve().is_relative_to(_BACKEND)


class _Group:
    def __init__(
        self,
        nbytes,
        resident = True,
    ):
        self.nbytes = nbytes
        host = torch.zeros(max(1, nbytes // 4))
        p = torch.nn.Parameter(torch.empty_like(host, device = "meta"), requires_grad = False)
        self.cpu_param_dict = {p: host}
        self.modules, self.parameters, self.buffers = [], [p], []
        self._unsloth_resident = resident
        self._unsloth_resident_bytes = nbytes if resident else 0
        self._unsloth_streamed_hooks = (None, None)
        self.offloaded = 0

    def offload_(self):
        self.offloaded += 1


class _Pipe:
    """A pipeline stand-in (weak-referenceable, as a DiffusionPipeline is)."""


@pytest.fixture
def te(monkeypatch):
    """A pipe whose text encoder has four 128 MiB resident groups."""
    groups = [_Group(128 << 20) for _ in range(4)]
    encoder = torch.nn.Linear(1, 1)
    encoder._unsloth_resident_room = 512
    encoder._unsloth_resident_device = torch.device("cpu")
    pipe = _Pipe()
    pipe.components = {"text_encoder": encoder, "vae": None}
    monkeypatch.setattr(dm, "_offload_groups", lambda m: groups if m is encoder else [])
    monkeypatch.setattr(dm, "_bump_placement_epoch", lambda: None)
    monkeypatch.setattr(dm, "_resident_tensors", lambda g: list(g.parameters))
    monkeypatch.setattr(dm, "_storage_nbytes", lambda t: (0,))
    for g in groups:
        g.parameters[0]._unsloth_nbytes = g.nbytes
    monkeypatch.setattr(dm, "_storage_nbytes", lambda t: (int(getattr(t, "_unsloth_nbytes", 0)),))
    repinned: list = []

    def keep(
        module,
        room,
        device,
        logger = None,
        only = None,
        last = None,
    ):
        kept = 0
        for g in groups:
            if only is not None and id(g) in only and not g._unsloth_resident:
                g._unsloth_resident = True
                kept += g.nbytes
        repinned.append(sorted(groups.index(g) for g in groups if only and id(g) in only))
        return kept >> 20

    monkeypatch.setattr(dm, "_keep_groups_resident", keep)
    monkeypatch.setattr(dm, "_BG_RESTORE_QUIET_S", 0.0)
    monkeypatch.setattr(dm, "_BG_RESTORE_POLL_S", 0.001)
    monkeypatch.delenv(dm.TE_BACKGROUND_RESTORE_ENV, raising = False)
    dm._mark_te_yields(pipe, True)
    return types.SimpleNamespace(pipe = pipe, encoder = encoder, groups = groups, repinned = repinned)


def test_the_release_records_what_yielded(te):
    restore = dm.release_resident_groups(te.pipe, 300, encoders_only = True)
    assert restore is not None and restore.encoders_only is True
    ((module, ids),) = restore.parts
    assert module is te.encoder and len(ids) == 3
    assert [g._unsloth_resident for g in te.groups] == [True, False, False, False]
    # no host copy was dropped, so nothing was copied back from the card
    assert all(g.cpu_param_dict for g in te.groups)


def _wait(job, timeout = 5.0):
    job.thread.join(timeout)
    assert not job.thread.is_alive()


def test_yielded_groups_come_back_between_requests_a_chunk_at_a_time(te, monkeypatch):
    monkeypatch.setattr(dm, "_BG_RESTORE_CHUNK_MIB", 128)
    restore = dm.release_resident_groups(te.pipe, 512, encoders_only = True)
    lock = threading.Lock()
    assert dm.restore_in_background(te.pipe, restore, lock = lock, busy = lambda: False)
    job = getattr(te.pipe, dm._BG_RESTORE_ATTR)
    _wait(job)
    assert all(g._unsloth_resident for g in te.groups)
    # one group per turn of the lock
    assert [len(r) for r in te.repinned] == [1, 1, 1, 1]
    assert dm.take_background_restore(te.pipe) is None


def test_a_waiting_request_keeps_them_streamed_and_takes_over_what_is_left(te):
    restore = dm.release_resident_groups(te.pipe, 512, encoders_only = True)
    busy = threading.Event()
    busy.set()
    lock = threading.Lock()
    assert dm.restore_in_background(te.pipe, restore, lock = lock, busy = busy.is_set)
    time.sleep(0.05)
    assert te.repinned == [] and not any(g._unsloth_resident for g in te.groups)
    with lock:
        left = dm.take_background_restore(te.pipe)
    assert left is not None and left.encoders_only is True
    assert sum(len(ids) for _m, ids in left.parts) == 4
    # the request hands them back at its end
    busy.clear()
    assert dm.restore_in_background(te.pipe, left, lock = lock, busy = busy.is_set)
    _wait(getattr(te.pipe, dm._BG_RESTORE_ATTR))
    assert all(g._unsloth_resident for g in te.groups)


def test_a_running_request_holds_the_lock_so_nothing_moves_under_it(te):
    restore = dm.release_resident_groups(te.pipe, 512, encoders_only = True)
    lock = threading.Lock()
    lock.acquire()
    assert dm.restore_in_background(te.pipe, restore, lock = lock, busy = lambda: False)
    time.sleep(0.05)
    assert te.repinned == []
    lock.release()
    _wait(getattr(te.pipe, dm._BG_RESTORE_ATTR))
    assert all(g._unsloth_resident for g in te.groups)


@pytest.mark.parametrize("case", ["not_yielding", "kill_switch", "denoiser_groups", "nothing"])
def test_other_restores_stay_on_the_request_path(te, monkeypatch, case):
    restore = dm.release_resident_groups(te.pipe, 512, encoders_only = True)
    if case == "not_yielding":
        dm._mark_te_yields(te.pipe, False)
    elif case == "kill_switch":
        monkeypatch.setenv(dm.TE_BACKGROUND_RESTORE_ENV, "0")
    elif case == "denoiser_groups":
        restore.encoders_only = False
    else:
        restore = None
    assert not dm.restore_in_background(te.pipe, restore, lock = threading.Lock(), busy = lambda: False)


def test_a_chained_restore_keeps_both_parts(te):
    first = dm.release_resident_groups(te.pipe, 128, encoders_only = True)
    second = dm.release_resident_groups(te.pipe, 384, encoders_only = True)
    both = dm.chained_restore(first, second)
    assert both.encoders_only is True and sum(len(ids) for _m, ids in both.parts) == 4


def test_a_yielding_encoder_keeps_a_pinned_host_copy_of_its_resident_groups(monkeypatch):
    """The host copy an edit streams the group from is pinned at load (as a streamed encoder's is), not dropped and
    rebuilt from the card at the edit (that copy back cost the edit ~1 s on an L4)."""
    monkeypatch.delenv(dm.RESIDENT_HOST_DROP_ENV, raising = False)
    pinned = []

    def pin_memory(self):
        pinned.append(self)
        return self.clone()

    monkeypatch.setattr(torch.Tensor, "pin_memory", pin_memory)
    monkeypatch.setattr(dm, "_bump_placement_epoch", lambda: None)
    monkeypatch.setattr(dm, "_fast_pin_supported", lambda *_a, **_k: False)

    def run(yields):
        host = torch.tensor([1.0, 2.0])
        p = torch.nn.Parameter(torch.empty_like(host, device = "meta"), requires_grad = False)
        group = types.SimpleNamespace(
            cpu_param_dict = {p: host}, modules = [], parameters = [p], buffers = [], _unsloth_resident = True
        )
        module = torch.nn.Linear(1, 1)
        setattr(module, dm.TE_YIELDS_ATTR, yields)
        monkeypatch.setattr(dm, "_offload_groups", lambda m: [group])
        pipe = types.SimpleNamespace()
        assert dm._defer_pinning(
            pipe, module, torch.device("cpu"), None, fast = False, lazy_resident = True
        )
        dm.start_background_pins(pipe)
        dm.finish_background_pins(pipe)
        return group

    pinned.clear()
    assert run(False).cpu_param_dict == {} and pinned == []
    pinned.clear()
    group = run(True)
    assert len(group.cpu_param_dict) == 1 and len(pinned) == 1
    assert not getattr(group, dm._HOST_DROPPED_ATTR, None)


def test_generate_hands_yielded_groups_to_the_background_and_takes_them_back_at_the_guard():
    src = (pathlib.Path(dm.__file__).parent / "diffusion.py").read_text(encoding = "utf-8")
    guard = src.index("te_bg_left = take_background_restore(state.pipe)")
    assert src.index("carried_restore, extra_mib = take_deferred_restore(") < guard
    end = src.index("elif restore_in_background(")
    assert (
        src.index("if kick_bg:\n", guard)
        < end
        < src.index("elif not defer_resident_restore(state.pipe, restore_resident):")
    )
    # the yield streams every resident encoder group, so the request sees the card a streaming load would
    at = src.index('reason = "a request the guard would refuse beside them"')
    assert "int(residency.resident_mib())\n" in src[at - 600 : at]
    # an edit streams every yielding encoder group before the guard prices it (the VAE-park branch then decides as
    # on a streaming load, instead of releasing the step graph's memory)
    early = src.index('reason = "an edit (the encoder yields to it)"')
    assert guard < early < src.index("if extra_mib > 0 and guard_reference_pixels > 0:", guard)
    # what it freed counts toward the request's own release (unless the live shortfall, read after it, set that)
    credit = src.index("extra_mib = max(0, int(extra_mib) - te_yield_mib)", early)
    assert src.index("# read after the yield", early) < credit
    assert credit < src.index(
        "restore_resident = release_resident_groups(state.pipe, extra_mib, logger)", early
    )


def test_a_lend_pauses_the_re_pin_and_the_next_request_takes_what_is_left(te):
    restore = dm.release_resident_groups(te.pipe, 512, encoders_only = True)
    busy = threading.Event()
    busy.set()
    lock = threading.Lock()
    assert dm.restore_in_background(te.pipe, restore, lock = lock, busy = busy.is_set)
    job = getattr(te.pipe, dm._BG_RESTORE_ATTR)
    with lock:
        dm.pause_background_restore(te.pipe)
    busy.clear()
    _wait(job)
    # another load counts on that room: nothing came back
    assert te.repinned == [] and not any(g._unsloth_resident for g in te.groups)
    with lock:
        left = dm.take_background_restore(te.pipe)
    assert left is not None and sum(len(ids) for _m, ids in left.parts) == 4


def test_teardown_stops_the_re_pin_and_drops_its_encoders(te):
    restore = dm.release_resident_groups(te.pipe, 512, encoders_only = True)
    lock = threading.Lock()
    assert dm.restore_in_background(te.pipe, restore, lock = lock, busy = lambda: True)
    job = getattr(te.pipe, dm._BG_RESTORE_ATTR)
    with lock:
        dm.stop_background_pins(te.pipe, timeout = 5.0)
    assert not job.thread.is_alive() and job.pending == []
    assert getattr(te.pipe, dm._BG_RESTORE_ATTR) is None
    assert te.repinned == []


def test_the_re_pin_pauses_when_another_consumer_takes_the_room(te, monkeypatch):
    monkeypatch.setattr(dm, "_BG_RESTORE_CHUNK_MIB", 128)
    te.encoder._unsloth_resident_device = torch.device("cuda", 0)
    free = [4096]

    def keep(
        module,
        room,
        device,
        logger = None,
        only = None,
        last = None,
    ):
        for g in te.groups:
            if id(g) in only:
                g._unsloth_resident = True
        te.repinned.append(len(only))
        free[0] -= 128
        if len(te.repinned) == 2:
            free[0] -= 2048  # another model loads beside it
        return 128

    monkeypatch.setattr(dm, "_keep_groups_resident", keep)
    monkeypatch.setattr(dm, "_bg_restore_free_mib", lambda device: free[0])
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None, raising = False)
    import core.inference.diffusion_cuda_graph as cg

    monkeypatch.setattr(cg, "synchronize_outside_capture", lambda device: None)
    restore = dm.release_resident_groups(te.pipe, 512, encoders_only = True)
    lock = threading.Lock()
    assert dm.restore_in_background(te.pipe, restore, lock = lock, busy = lambda: False)
    _wait(getattr(te.pipe, dm._BG_RESTORE_ATTR))
    assert te.repinned == [1, 1]
    with lock:
        left = dm.take_background_restore(te.pipe)
    assert left is not None and sum(len(ids) for _m, ids in left.parts) == 2


def test_two_encoders_each_re_pin_only_their_own_groups(te, monkeypatch):
    second = [_Group(128 << 20) for _ in range(2)]
    encoder_2 = torch.nn.Linear(1, 1)
    encoder_2._unsloth_resident_room = 256
    encoder_2._unsloth_resident_device = torch.device("cpu")
    te.pipe.components["text_encoder_2"] = encoder_2
    for g in second:
        g.parameters[0]._unsloth_nbytes = g.nbytes
    every = {id(te.encoder): te.groups, id(encoder_2): second}
    monkeypatch.setattr(dm, "_offload_groups", lambda m: every.get(id(m), []))

    def keep(
        module,
        room,
        device,
        logger = None,
        only = None,
        last = None,
    ):
        kept = 0
        for g in every[id(module)]:
            if id(g) in only and not g._unsloth_resident:
                g._unsloth_resident = True
                kept += g.nbytes
        te.repinned.append(len(only))
        return kept >> 20

    monkeypatch.setattr(dm, "_keep_groups_resident", keep)
    restore = dm.release_resident_groups(te.pipe, 2048, encoders_only = True)
    parts = {id(m): ids for m, ids in restore.parts}
    assert parts[id(te.encoder)] == {id(g) for g in te.groups if not g._unsloth_resident}
    assert parts[id(encoder_2)] == {id(g) for g in second}
    lock = threading.Lock()
    assert dm.restore_in_background(te.pipe, restore, lock = lock, busy = lambda: False)
    _wait(getattr(te.pipe, dm._BG_RESTORE_ATTR))
    assert all(g._unsloth_resident for g in te.groups + second)
    assert 0 not in te.repinned


def test_a_tied_pair_re_pins_in_one_chunk(te, monkeypatch):
    monkeypatch.setattr(dm, "_BG_RESTORE_CHUNK_MIB", 128)
    a, b = te.groups[2], te.groups[3]
    a._unsloth_tied_groups, b._unsloth_tied_groups = [b], [a]
    restore = dm.release_resident_groups(te.pipe, 512, encoders_only = True)
    lock = threading.Lock()
    assert dm.restore_in_background(te.pipe, restore, lock = lock, busy = lambda: False)
    _wait(getattr(te.pipe, dm._BG_RESTORE_ATTR))
    assert all(g._unsloth_resident for g in te.groups)
    assert [len(r) for r in te.repinned] == [1, 1, 2]
