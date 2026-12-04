# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The CUTLASS int8 race of shapes with no stored verdict runs after the first image (CPU, fakes only).

Before, a fresh install raced every int8 weight shape inside the load (22-26 s on an L4) and again inside the first
render (7-8 s), all before the first image. Those shapes now run the probed Triton kernel (same output, bit for bit)
until the race has run between renders; its verdicts persist as before."""

from __future__ import annotations

import contextlib
import threading
import time
import types

import pytest

from core.inference import diffusion_int8_cutlass as cut
from core.inference import diffusion_int8_cutlass_defer as defer
from core.inference import diffusion_int8_gemm as g8

torch = pytest.importorskip("torch")


def _cut_dicts():
    """Every per-device ``_CUT_*`` dict diffusion_int8_gemm keeps, including ones added after this file was written."""
    return [v for k, v in vars(g8).items() if k.startswith("_CUT_") and isinstance(v, dict)]


_DICTS = (
    *_cut_dicts(),
    cut._PROBED,
)
_WINNERS = {512: None, 4096: 1, 4224: 8, 16384: 2}


@pytest.fixture(autouse = True)
def _clean(monkeypatch):
    for env in (
        cut.ROW_RACE_ENV,
        cut.HUGE_RACE_ENV,
        cut.LIVE_RACE_ENV,
        cut.CUTLASS_ENV,
        defer.DEFER_ENV,
        defer.MAX_RENDERS_ENV,
        defer.PER_RENDER_ENV,
    ):
        monkeypatch.delenv(env, raising = False)
    monkeypatch.setenv(defer.IDLE_ENV, "0")
    for d in _DICTS:
        d.clear()
    defer._reset_for_tests()
    yield
    defer._reset_for_tests()
    for d in _DICTS:
        d.clear()


class _W:
    def __init__(self, n, k):
        self.qdata = torch.zeros(n, k, dtype = torch.int8)
        self.scale = torch.ones(n, 1, dtype = torch.bfloat16)


def _rec(n = 64, k = 32):
    return (torch.nn.Linear(k, n, bias = False), ("v2", None, None, _W(n, k), True))


def _env(
    monkeypatch,
    table,
    stored = None,
    gate = None,
):
    monkeypatch.setattr(g8, "cutlass_wanted", lambda cap: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index = None: (8, 9))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a_: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "device", lambda *a_: contextlib.nullcontext())
    monkeypatch.setattr(cut, "probed_tiles", lambda index: (1, 2, 8))
    monkeypatch.setattr(cut, "eligible", lambda *a_: True)
    monkeypatch.setattr(cut, "_stored_tiles", lambda index, fam: stored)
    monkeypatch.setattr(g8, "_cut_cache_key", lambda index: "ck")
    monkeypatch.setattr(
        g8,
        "_cut_cache_read",
        lambda: {k_: dict(v) if isinstance(v, dict) else v for k_, v in table.items()},
    )
    monkeypatch.setattr(g8, "_cut_cache_write", lambda t: table.clear() or table.update(t))
    monkeypatch.setattr(g8, "_xs_dtype", lambda *a_: torch.float32)
    monkeypatch.setattr(g8, "_huge_race_fits", lambda *a_: True)
    to = torch.Tensor.to
    monkeypatch.setattr(
        torch.Tensor,
        "to",
        lambda self, *a_, **k_: self
        if a_ and isinstance(a_[0], torch.device)
        else to(self, *a_, **k_),
    )
    raced = []

    def fake_race(index, w, ws, bias, xs_dt, today, m, *a_, **k_):
        if gate is not None:
            gate(int(w.shape[0]), m)
        raced.append((int(w.shape[0]), m, today is None))
        return {"tile": _WINNERS[m], "us": {"8": 1.0, "today": 2.0}, "m": m}

    monkeypatch.setattr(cut, "race", fake_race)
    return raced


def _key(n = 64, k = 32):
    return g8._cut_key(n, k, torch.float32, torch.bfloat16, False)


def _call(
    m,
    n = 64,
    k = 32,
):
    """The operands one int8 GEMM call of ``m`` rows hands the op body (key = ``_key(n, k)``)."""
    a = torch.zeros(m, k, dtype = torch.int8)
    w = torch.zeros(n, k, dtype = torch.int8)
    xs = torch.ones(m, dtype = torch.float32)
    ws = torch.ones(n, dtype = torch.bfloat16)
    return a, w, xs, ws, None


def _wait_state(*states, timeout = 10.0):
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        st = defer.status()
        if st["state"] in states and not st["running"]:
            return st
        time.sleep(0.01)
    raise AssertionError(f"deferred race stuck: {defer.status()}")


def _image_load(
    index,
    recs,
    triton = True,
):
    g8._CUT_TRITON_ON[index] = triton
    with defer.allow():
        return g8._plan_or_defer(index, recs, triton, False)


def test_first_render_does_not_wait_on_the_race(monkeypatch):
    table: dict = {}
    raced = _env(monkeypatch, table)
    plan = _image_load(0, [_rec()])
    # nothing raced in the load: the shape runs the Triton kernel (no plan entry) until the race has run
    assert raced == [] and plan == {} and _key() not in g8._CUT_PLAN[0]
    assert defer.status()["state"] == "pending"
    t0 = time.perf_counter()
    assert defer.render_begin() is False
    assert time.perf_counter() - t0 < 0.5
    # the render's large calls record their row bucket for the race (a 1024^2 FLUX.3 joint call: 4176 rows)
    g8._defer_note_rows(0, *_call(4176))
    g8._defer_note_rows(0, *_call(300))
    assert table["ck|rows"] == {repr(_key()): [4224]}
    assert g8._cutlass_tile(0, *_call(4176)) is None  # the call stays on the Triton path
    time.sleep(0.2)
    assert (
        raced == [] and defer.status()["state"] == "pending"
    )  # nothing races while the render runs
    defer.render_end()
    _wait_state("done")


def test_race_runs_after_the_first_image_and_persists_its_verdict(monkeypatch):
    table: dict = {}
    raced = _env(monkeypatch, table)
    _image_load(0, [_rec()])
    defer.render_begin()
    g8._defer_note_rows(0, *_call(4176))
    defer.render_end()
    st = _wait_state("done")
    # the race the load used to run, at the first image's real row bucket, against the Triton kernel; the 16384-row
    # point waits for a call of 8192+ rows (none in this image), and such a call runs today's path meanwhile
    assert raced == [(64, 512, False), (64, 4224, False)]
    assert st["shapes"] == 1 and st["raced"] == 1 and st["won"] == 1
    assert g8._CUT_PLAN[0][_key()] == {512: None, 4224: 8, 16384: None}
    assert g8._cutlass_tile(0, *_call(4176)) == 8
    assert g8._cutlass_tile(0, *_call(16400)) is None  # never the 4224-row winner at video rows
    # persisted like a load-time race: the next load reads it back
    assert table["ck"][repr(_key())] == {"512": None, "4224": 8, "16384": "unseen"}
    assert table["ck|rows"] == {repr(_key()): [4224]}
    # the next render re-records its CUDA graphs on the winner, once; a nested pass never does
    assert defer.render_begin() is True
    defer.render_end()
    assert defer.render_begin() is False
    defer.render_end()
    defer._STATE["refresh"] = True
    assert defer.render_begin() is True
    defer._STATE["refresh"] = True
    assert defer.render_begin() is False  # hires / Detailer pass inside the render
    defer.render_end()
    defer.render_end()
    assert defer.render_begin() is True
    defer.render_end()


def test_the_first_image_s_8192_row_calls_race_the_16384_row_point(monkeypatch):
    table: dict = {}
    raced = _env(monkeypatch, table)
    _image_load(0, [_rec()])
    defer.render_begin()
    g8._defer_note_rows(0, *_call(4176))
    g8._defer_note_rows(0, *_call(16400))
    defer.render_end()
    _wait_state("done")
    assert raced == [(64, 512, False), (64, 4224, False), (64, 16384, False)]
    assert g8._CUT_PLAN[0][_key()] == {512: None, 4224: 8, 16384: 2}
    assert table["ck"][repr(_key())] == {"512": None, "4224": 8, "16384": 2}
    assert table["ck|rows"] == {repr(_key()): [4224, 16384]}  # the next load races it too


def test_a_later_8192_row_call_races_the_16384_row_point_after_its_render(monkeypatch):
    monkeypatch.setenv(defer.IDLE_ENV, "600")
    table: dict = {}
    raced = _env(monkeypatch, table)
    _image_load(0, [_rec()])
    defer.render_begin()
    g8._defer_note_rows(0, *_call(4176))
    defer.render_end()
    assert (
        defer.render_begin() is True
    )  # render 2 waits for the one shape render 1's end owed, then re-records
    assert raced == [(64, 512, False), (64, 4224, False)]
    # render 2 goes to 2048^2: its 16400-row calls run today's path and ask for the 16384-row race
    a, w, xs, ws, bias = _call(16400)
    g8._huge_later(0, w, xs, ws, bias)
    g8._huge_later(0, w, xs, ws, bias)
    assert g8._cutlass_tile(0, a, w, xs, ws, bias) is None
    assert table["ck|rows"] == {repr(_key()): [4224, 16384]}
    defer.render_end()
    defer.render_begin()  # render 3 waits for that one point, not more
    assert raced[2:] == [(64, 16384, False)]
    assert g8._CUT_PLAN[0][_key()] == {512: None, 4224: 8, 16384: 2}
    assert g8._cutlass_tile(0, a, w, xs, ws, bias) == 2
    assert table["ck"][repr(_key())] == {"512": None, "4224": 8, "16384": 2}
    defer.render_end()


def test_the_16384_row_race_keeps_a_step_veto_made_while_it_waited(monkeypatch):
    """The 16384-row point updates the live plan entry, never the snapshot taken when it was deferred."""
    monkeypatch.setenv(defer.IDLE_ENV, "600")
    table: dict = {}
    raced = _env(monkeypatch, table)
    _image_load(0, [_rec()])
    defer.render_begin()
    g8._defer_note_rows(0, *_call(4176))
    defer.render_end()
    defer.render_begin()
    assert g8._CUT_PLAN[0][_key()] == {512: None, 4224: 8, 16384: None}
    g8._step_back(0, [(_key(), 4224)])  # the whole step ran slower on the 4224-row winner
    assert _key() not in g8._CUT_PLAN[0]
    a, w, xs, ws, bias = _call(16400)
    g8._huge_later(0, w, xs, ws, bias)
    defer.render_end()
    defer.render_begin()
    assert raced[-1] == (64, 16384, False)
    assert g8._CUT_PLAN[0][_key()] == {512: None, 4224: None, 16384: 2}
    assert g8._cutlass_tile(0, *_call(4176)) is None
    assert g8._cutlass_tile(0, a, w, xs, ws, bias) == 2
    defer.render_end()


def test_an_unseen_16384_row_point_defers_nothing_on_the_next_load(monkeypatch):
    skey = repr(_key())
    table = {"ck": {skey: {"512": None, "4224": 8, "16384": "unseen"}}, "ck|rows": {skey: [4224]}}
    raced = _env(monkeypatch, table, stored = (1, 2, 8))
    plan = _image_load(0, [_rec()])
    assert raced == [] and plan[_key()] == {512: None, 4224: 8, 16384: None}
    assert defer.status()["state"] == "none" and not g8._CUT_DEFER_KEYS


def test_a_stored_8192_row_call_defers_only_the_16384_row_point(monkeypatch):
    skey = repr(_key())
    table = {
        "ck": {skey: {"512": None, "4224": 8, "16384": "unseen"}},
        "ck|rows": {skey: [4224, 16384]},
    }
    raced = _env(monkeypatch, table, stored = (1, 2, 8))
    _image_load(0, [_rec()])
    assert raced == [] and defer.status()["state"] == "pending"
    defer.render_begin()
    defer.render_end()
    _wait_state("done")
    assert raced == [(64, 16384, False)]
    assert g8._CUT_PLAN[0][_key()] == {512: None, 4224: 8, 16384: 2}


def test_a_video_load_races_the_16384_row_point_an_image_load_left(monkeypatch):
    skey = repr(_key())
    table = {"ck": {skey: {"512": None, "4224": 8, "16384": "unseen"}}, "ck|rows": {skey: [4224]}}
    raced = _env(monkeypatch, table, stored = (1, 2, 8))
    _image_load(0, [_rec()])
    assert raced == [] and g8._CUT_PLAN[0][_key()][16384] is None
    g8._plan_or_defer(0, [_rec()], True, False)  # not armed: races at load, as before
    assert raced == [(64, 16384, False)]
    assert g8._CUT_PLAN[0][_key()] == {512: None, 4224: 8, 16384: 2}
    assert not g8._CUT_HUGE_UNSEEN.get(0)


def test_a_stored_verdict_races_and_defers_nothing(monkeypatch):
    skey = repr(_key())
    table = {"ck": {skey: {"512": None, "4224": 8, "16384": 2}}, "ck|rows": {skey: [4224]}}
    raced = _env(monkeypatch, table, stored = (1, 2, 8))
    plan = _image_load(0, [_rec()])
    assert raced == [] and plan[_key()] == {512: None, 4224: 8, 16384: 2}
    assert defer.status()["state"] == "none" and not g8._CUT_DEFER_KEYS
    assert (
        g8._cutlass_tile(0, *_call(4176)) == 8
    )  # the first render already runs the winner, as before


def test_only_the_unstored_shapes_wait(monkeypatch):
    skey = repr(_key())
    table = {"ck": {skey: {"512": None, "4096": 1, "16384": 2}}}
    raced = _env(monkeypatch, table, stored = (1, 2, 8))
    plan = _image_load(0, [_rec(), _rec(96, 32), _rec(96, 32)])
    assert raced == [] and plan == {_key(): {512: None, 4096: 1, 16384: 2}}
    assert defer.status()["shapes"] == 1  # one unit per shape, not per Linear
    defer.render_begin()
    defer.render_end()
    _wait_state("done")
    assert raced == [(96, 512, False), (96, 4096, False)]


def test_opt_out_races_at_load(monkeypatch):
    monkeypatch.setenv(defer.DEFER_ENV, "0")
    raced = _env(monkeypatch, {})
    plan = _image_load(0, [_rec()])
    assert raced == [(64, 512, False), (64, 4096, False), (64, 16384, False)]
    assert plan[_key()] == {512: None, 4096: 1, 16384: 2}
    assert defer.status()["state"] == "none"


@pytest.mark.parametrize("case", ["not_an_image_load", "force", "no_triton"])
def test_loads_that_keep_racing_at_load(monkeypatch, case):
    raced = _env(monkeypatch, {})
    if case == "not_an_image_load":  # a video load has no render hooks to run it later
        g8._plan_or_defer(0, [_rec()], True, False)
    elif case == "force":
        monkeypatch.setenv(cut.CUTLASS_ENV, "1")
        _image_load(0, [_rec()])
    else:  # CUTLASS is the only fused path: deferring would change the module swap
        _image_load(0, [_rec()], triton = False)
    assert len(raced) == 3 and defer.status()["state"] == "none"


def test_a_render_waits_only_for_the_shape_in_flight(monkeypatch):
    monkeypatch.setenv(defer.MAX_RENDERS_ENV, "0")  # the idle-spell path alone
    release = threading.Event()
    racing = threading.Event()

    def gate(n, m):
        if n == 64 and m == 512:
            racing.set()
            assert release.wait(10)

    raced = _env(monkeypatch, {}, gate = gate)
    _image_load(0, [_rec(), _rec(96, 32)])
    defer.render_begin()
    defer.render_end()
    assert racing.wait(10)
    began = threading.Event()
    t = threading.Thread(target = lambda: (defer.render_begin(), began.set()))
    t.start()
    time.sleep(0.2)
    assert not began.is_set()  # the shape in flight finishes first (its timings stay clean)
    release.set()
    assert began.wait(10)
    t.join()
    time.sleep(0.3)
    assert [r[0] for r in raced] == [64, 64]  # the next shape waits for the render to end
    assert defer.status()["waits"] == 1
    defer.render_end()
    _wait_state("done")
    assert [r[0] for r in raced] == [64, 64, 96, 96]


def test_unload_drops_the_queued_race(monkeypatch):
    raced = _env(monkeypatch, {})
    _image_load(0, [_rec()])
    g8.cancel_deferred_race()
    assert defer.status()["state"] == "cancelled" and not g8._CUT_DEFER_KEYS
    defer.render_begin()
    defer.render_end()
    time.sleep(0.3)
    assert raced == []


def test_image_backend_render_hook(monkeypatch):
    from core.inference.diffusion import DiffusionBackend

    resets = []
    handle = types.SimpleNamespace(reset = lambda: resets.append(1), cache = {})
    backend = object.__new__(DiffusionBackend)
    backend._lock = threading.RLock()
    backend._state = types.SimpleNamespace(cuda_graphs = (handle,), bg_compile = None)
    with backend._int8_defer_render():
        assert defer.allowed()  # a deferred speed install inside the render defers too
    assert resets == [] and not defer.allowed()
    defer._STATE["refresh"] = True  # winners landed between renders
    with backend._int8_defer_render():
        pass
    assert resets == [1]
    with backend._int8_defer_render():
        pass
    assert resets == [1]
    monkeypatch.setenv(defer.DEFER_ENV, "0")
    with backend._int8_defer_render():
        assert not defer.allowed()


def test_a_waiting_render_re_records_on_the_shape_that_just_won(monkeypatch):
    """Each shape's winner is published with the refresh before a render waiting on it is let in, not only once the
    whole card's job ends: else a graph recorded on that shape keeps replaying the Triton launches."""
    monkeypatch.setenv(defer.MAX_RENDERS_ENV, "0")  # the idle-spell path alone
    release = threading.Event()
    racing = threading.Event()

    def gate(n, m):
        if n == 64 and m == 512:
            racing.set()
            assert release.wait(10)

    _env(monkeypatch, {}, gate = gate)
    _image_load(0, [_rec(), _rec(96, 32)])
    defer.render_begin()
    defer.render_end()
    assert racing.wait(10)
    got = []
    t = threading.Thread(target = lambda: got.append(defer.render_begin()))
    t.start()
    time.sleep(0.2)
    release.set()
    t.join(10)
    assert _key() in g8._CUT_PLAN[0]
    assert got == [True]
    assert (
        defer.status()["pending_units"] == 1
    )  # the 96-row shape still waits for the next idle spell
    defer.render_end()
    _wait_state("done")
    assert defer.render_begin() is True  # the 96-row shape won too
    defer.render_end()


def test_a_shape_that_lost_asks_no_re_record(monkeypatch):
    monkeypatch.setitem(_WINNERS, 4096, None)
    monkeypatch.setitem(_WINNERS, 16384, None)
    _env(monkeypatch, {})
    _image_load(0, [_rec()])
    defer.render_begin()
    defer.render_end()
    st = _wait_state("done")
    assert st["raced"] == 1 and st["won"] == 0
    assert defer.render_begin() is False
    defer.render_end()


def test_a_capture_on_another_card_never_waits_on_the_race(monkeypatch):
    """The deferred unit holds only its own card off captures across its sustained timings: a video capture on another
    card records meanwhile, one on the race's card waits (then runs eager), and a recording on the race's card makes
    the unit retry later."""
    from core.inference import diffusion_cuda_graph as cg

    racing = threading.Event()
    release = threading.Event()

    def plan(
        index,
        recs,
        triton_on,
        logger = None,
    ):
        racing.set()
        assert release.wait(10)
        return {}

    monkeypatch.setattr(g8, "_cutlass_plan", plan)
    monkeypatch.setattr(torch.cuda, "device", lambda *a_: contextlib.nullcontext())
    monkeypatch.setattr(cg, "OUTSIDE_WAIT_S", 0.3)
    out = []
    race = threading.Thread(target = lambda: out.append(g8._defer_unit(0, None, (), _key(), None)))
    race.start()
    try:
        assert racing.wait(10)
        entered = threading.Event()

        def capture_other_card():
            with cg._capturing(1):
                entered.set()

        t = threading.Thread(target = capture_other_card)
        t.start()
        assert entered.wait(2)  # no wait on the race of card 0
        t.join(5)
        with pytest.raises(cg.CaptureRefused):
            with cg._capturing(0):
                pass
        # a capture whose card is unknown waits too (it may be the race's card)
        monkeypatch.setattr(
            torch.cuda, "current_device", lambda: (_ for _ in ()).throw(RuntimeError("no card"))
        )
        with pytest.raises(cg.CaptureRefused):
            with cg._capturing():
                pass
    finally:
        release.set()
        race.join(10)
    assert out == [0]
    assert not cg._DEVICE_HOLDS and not cg._DEVICE_DEPTH
    with cg._capturing(0):
        pass  # the hold is gone
    with cg._capturing(1):
        assert g8._defer_unit(0, None, (), _key(), None) == 0  # another card records: the race runs
    with cg._capturing(0):
        assert g8._defer_unit(0, None, (), _key(), None) is False  # its own card records: retried
    assert not cg._DEVICE_HOLDS and not cg._DEVICE_DEPTH


def test_the_race_frees_memory_only_while_no_card_records(monkeypatch):
    """``torch.cuda.empty_cache`` frees cached blocks on every card: inside the deferred unit it never runs beside
    another card's recording, and other threads keep the real one."""
    from core.inference import diffusion_cuda_graph as cg

    freed = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: freed.append(threading.get_ident()))
    real = torch.cuda.empty_cache
    seen = {}

    def plan(
        index,
        recs,
        triton_on,
        logger = None,
    ):
        torch.cuda.empty_cache()
        seen["inside"] = torch.cuda.empty_cache
        return {}

    monkeypatch.setattr(g8, "_cutlass_plan", plan)
    monkeypatch.setattr(torch.cuda, "device", lambda *a_: contextlib.nullcontext())
    recording, done = threading.Event(), threading.Event()

    def record_on_card_1():
        with cg._capturing(1):
            recording.set()
            assert done.wait(10)

    t = threading.Thread(target = record_on_card_1)
    t.start()
    try:
        assert recording.wait(5)
        assert g8._defer_unit(0, None, (), _key(), None) == 0
    finally:
        done.set()
        t.join(5)
    assert freed == []  # skipped beside card 1's recording
    assert g8._defer_unit(0, None, (), _key(), None) == 0
    assert freed == [threading.get_ident()]
    assert torch.cuda.empty_cache is real and seen["inside"] is not real


def test_a_failed_load_drops_only_its_own_shapes(monkeypatch):
    """The pre-publication rollback cancels the shapes its own arm deferred (they hold its modules), not another's."""
    from core.inference import diffusion as diff

    raced = _env(monkeypatch, {})
    with defer.allow():  # an earlier owner (a render) with a shape still queued
        g8._plan_or_defer(0, [_rec(96, 32)], True, False)
    token = defer.arm()  # the failing load
    try:
        g8._CUT_TRITON_ON[0] = True
        g8._plan_or_defer(0, [_rec()], True, False)
        assert defer.status()["pending_units"] == 4  # (before + one shape) per owner
        diff._cancel_int8_defer_of_this_load()
    finally:
        defer.disarm(token)
    assert defer.status()["pending_units"] == 2
    assert list(g8._CUT_DEFER_KEYS[0]) == [
        g8._cut_key(96, 32, torch.float32, torch.bfloat16, False)
    ]
    diff._cancel_int8_defer_of_this_load()  # not armed here: cancels nothing
    assert defer.status()["pending_units"] == 2
    defer.render_begin()
    defer.render_end()
    _wait_state("done")
    assert [r[0] for r in raced] == [96, 96]


def test_cancel_waits_for_a_finalizer_already_past_job_removal(monkeypatch):
    """cancel() waits for a finalizer already past job removal; it must not touch a new load."""
    table: dict = {}
    _env(monkeypatch, table)
    finishing = threading.Event()
    release = threading.Event()
    after = g8._defer_after

    def slow_after(index, owner = None):
        finishing.set()
        assert release.wait(10)
        return after(index, owner)

    monkeypatch.setattr(g8, "_defer_after", slow_after)
    _image_load(0, [_rec()])
    defer.render_begin()
    defer.render_end()
    assert finishing.wait(10)
    assert defer._STATE["refresh"] is True  # the shape's win was published with its unit
    cancelled = threading.Event()
    t = threading.Thread(target = lambda: (g8.cancel_deferred_race(), cancelled.set()))
    t.start()
    assert not cancelled.wait(0.3)  # the finalizer in flight belongs to the load being dropped
    release.set()
    assert cancelled.wait(10)
    t.join(5)
    # the replacement load on the same card (a fresh one: nothing stored): nothing of the old one touches it
    monkeypatch.setattr(g8, "_defer_after", after)
    g8._CUT_PLAN.clear()
    g8._CUT_DONE.clear()
    table.clear()
    _image_load(0, [_rec()])
    assert _key() in g8._CUT_DEFER_KEYS[0]
    assert defer.status()["state"] == "pending" and defer.status()["pending_units"] == 2
    assert defer.render_begin() is False
    defer.render_end()
    _wait_state("done")


def test_a_finalizer_outliving_the_cancel_wait_touches_only_its_own_load(monkeypatch):
    table: dict = {}
    _env(monkeypatch, table)
    finishing = threading.Event()
    release = threading.Event()
    after = g8._defer_after

    def slow_after(index, owner = None):
        finishing.set()
        assert release.wait(10)
        return after(index, owner)

    monkeypatch.setattr(g8, "_defer_after", slow_after)
    _image_load(0, [_rec()])
    defer.render_begin()
    defer.render_end()
    assert finishing.wait(10)
    monkeypatch.setattr(defer.cancel, "__defaults__", (0.2, None))
    g8.cancel_deferred_race()  # gives up waiting
    monkeypatch.setattr(g8, "_defer_after", after)
    g8._CUT_PLAN.clear()
    g8._CUT_DONE.clear()
    table.clear()
    blocked = threading.Event()

    def gate(n, m):
        blocked.wait(10)

    monkeypatch.setattr(
        cut, "race", lambda *a_, **k_: (gate(0, 0), {"tile": 1, "us": {}, "m": 0})[1]
    )
    _image_load(0, [_rec()])
    release.set()
    deadline = time.perf_counter() + 5
    while defer.status()["running"] and time.perf_counter() < deadline:
        time.sleep(0.01)
    assert _key() in g8._CUT_DEFER_KEYS[0]  # the replacement's key survives the old finalizer
    assert defer.status()["state"] == "pending"
    assert defer.render_begin() is False
    blocked.set()
    defer.render_end()
    _wait_state("done")


def test_a_complete_stored_race_is_served_without_a_stored_tile_verdict(monkeypatch):
    """An upgrade that moves the tile-probe key (no stored tile verdict) keeps a card's complete stored races: the
    load probes the tiles, as before the deferral, and the first image already runs the stored winner."""
    skey = repr(_key())
    table = {"ck": {skey: {"512": None, "4224": 8, "16384": 2}}, "ck|rows": {skey: [4224]}}
    raced = _env(monkeypatch, table, stored = None)
    plan = _image_load(0, [_rec()])
    assert raced == [] and plan[_key()] == {512: None, 4224: 8, 16384: 2}
    assert defer.status()["state"] == "none" and not g8._CUT_DEFER_KEYS
    assert g8._cutlass_tile(0, *_call(4176)) == 8


def test_an_incomplete_race_without_a_tile_verdict_still_waits(monkeypatch):
    skey = repr(_key())
    table = {"ck": {skey: {"512": None, "4224": 8}}, "ck|rows": {skey: [4224]}}
    raced = _env(monkeypatch, table, stored = None)
    plan = _image_load(0, [_rec()])
    assert raced == [] and plan == {} and defer.status()["state"] == "pending"


def test_an_unrelated_gemm_edit_keeps_the_stored_tile_verdicts(monkeypatch):
    """The tile-probe key covers the probe's own code, not every byte of diffusion_int8_gemm.py: an edit elsewhere
    there (this deferral itself) must not drop every card's tile verdict on upgrade."""
    import pathlib

    from core.inference import diffusion_probe_cache as pc

    def digest():
        return pc.Namespace("int8_cutlass_tiles", cut.PROBE_PERSIST_SOURCES)._source_digest()

    before = digest()
    read = pathlib.Path.read_bytes

    def edited(self):
        data = read(self)
        return (
            data + b"\n\ndef _unrelated_new_helper():\n    return 1\n"
            if self.name == "diffusion_int8_gemm.py"
            else data
        )

    monkeypatch.setattr(pathlib.Path, "read_bytes", edited)
    assert digest() == before
    # the probe's diffusion_int8_gemm input still keys it, through the race code digest in _probe_extra
    assert "tie_operands" in g8._RACE_SOURCES["diffusion_int8_gemm"]


def _back_to_back(
    monkeypatch,
    bound = "1",
    per_render = "0",
):
    """Back-to-back client: the 600 s idle setting means no idle spell ever starts the race. The drain tests turn the
    per-render quota off (``per_render = None`` keeps the default)."""
    monkeypatch.setenv(defer.IDLE_ENV, "600")
    if bound is not None:
        monkeypatch.setenv(defer.MAX_RENDERS_ENV, bound)
    if per_render is not None:
        monkeypatch.setenv(defer.PER_RENDER_ENV, per_render)


def test_per_render_0_runs_no_race_inside_a_back_to_back_request(monkeypatch):
    """#21047 alone: no back-to-back render waits for the race, so a never-idle client stays on Triton."""
    _back_to_back(monkeypatch, bound = None)
    raced = _env(monkeypatch, {})
    _image_load(0, [_rec(), _rec(96, 32)])
    for _ in range(4):
        t0 = time.perf_counter()
        assert defer.render_begin() is False
        assert time.perf_counter() - t0 < 0.5
        g8._defer_note_rows(0, *_call(4176))
        defer.render_end()
    time.sleep(0.2)
    st = defer.status()
    assert defer.max_renders() == 0 and defer.per_render() == 0
    assert raced == [] and st["drains"] == 0 and st["waits"] == 0 and st["state"] == "pending"
    assert g8._cutlass_tile(0, *_call(4176)) is None
    monkeypatch.setenv(defer.IDLE_ENV, "0.05")
    with defer._COND:
        defer._COND.notify_all()
    _wait_state("done")
    assert [r[0] for r in raced] == [64, 64, 96, 96]
    t0 = time.perf_counter()
    assert defer.render_begin() is True
    assert time.perf_counter() - t0 < 0.5
    defer.render_end()
    assert defer.status()["waits"] == 0 and g8._cutlass_tile(0, *_call(4176)) == 8


def _shapes(*ns):
    return [_rec(n, 32) for n in ns]


def _raced_shapes(raced):
    return [n for i, (n, _m, _t) in enumerate(raced) if i == 0 or raced[i - 1][0] != n]


def test_a_never_idle_client_races_one_shape_per_render(monkeypatch):
    """Option 2 of #21047: each back-to-back render's end owes one weight shape, so a client that never idles reaches
    the CUTLASS winners after one render per shape, and no request waits for more than one shape."""
    _back_to_back(monkeypatch, bound = None, per_render = None)
    raced = _env(monkeypatch, {})
    _image_load(0, _shapes(64, 96, 128))
    refreshes, tiles = [], []
    for r in range(1, 6):
        refreshes.append(defer.render_begin())
        # render r runs after r - 1 render ends, each owing one shape: deterministic, the start waits for it
        assert _raced_shapes(raced) == [64, 96, 128][: r - 1], (r, raced)
        tiles.append(g8._cutlass_tile(0, *_call(4176)))
        g8._defer_note_rows(0, *_call(4176))
        defer.render_end()
    # eager calls take the 64-row shape's winner from render 2; graphs re-record once, after the last shape
    assert tiles == [None, 8, 8, 8, 8]
    assert refreshes == [False, False, False, True, False]
    st = _wait_state("done")
    assert defer.per_render() == 1 and defer.max_renders() == 0
    assert st["drains"] == 0 and st["trickled"] == 3 and st["won"] == 3 and st["gave_up"] == 0


def test_the_next_request_waits_for_one_shape_never_the_rest(monkeypatch):
    _back_to_back(monkeypatch, bound = None, per_render = None)
    release = threading.Event()
    racing = threading.Event()

    def gate(n, m):
        if n == 64:
            racing.set()
            assert release.wait(10)

    raced = _env(monkeypatch, {}, gate = gate)
    _image_load(0, _shapes(64, 96, 128))
    defer.render_begin()
    defer.render_end()
    assert racing.wait(
        10
    )  # render 1's end starts its shape at once, the client's turnaround absorbs part of it
    out = []
    t = threading.Thread(target = lambda: out.append(defer.render_begin()))
    t.start()
    time.sleep(0.2)
    assert not out  # render 2 waits for that shape ...
    release.set()
    t.join(10)
    assert out == [False]
    time.sleep(0.3)
    assert _raced_shapes(raced) == [64]  # ... and only for it: the rest wait for later render ends
    st = defer.status()
    assert st["waits"] == 1 and st["pending_units"] == 2 and st["state"] == "running"
    defer.render_end()
    assert defer.render_begin() is False and _raced_shapes(raced) == [64, 96]
    defer.render_end()


def test_a_quota_unit_held_off_past_the_deadline_gives_up_for_the_load(monkeypatch):
    """A quota shape a capture keeps refusing ends the wait at the deadline once; later renders never wait again."""
    _back_to_back(monkeypatch, bound = None, per_render = None)
    _env(monkeypatch, {})
    monkeypatch.setattr(g8, "_defer_unit", lambda *a_, **k_: False)
    monkeypatch.setattr(defer, "_RETRY_S", 0.05)
    monkeypatch.setattr(defer, "_WAIT_MAX_S", 0.3)
    _image_load(0, _shapes(64, 96))
    defer.render_begin()
    defer.render_end()
    t0 = time.perf_counter()
    defer.render_begin()
    assert 0.25 < time.perf_counter() - t0 < 2.0
    assert defer.status()["gave_up"] == 1
    defer.render_end()
    monkeypatch.setattr(defer, "_WAIT_MAX_S", 5.0)
    for _ in range(2):
        t0 = time.perf_counter()
        defer.render_begin()
        assert time.perf_counter() - t0 < 0.5
        defer.render_end()
    assert defer.status()["gave_up"] == 1


def test_the_finalizer_runs_before_the_render_after_the_last_quota_shape(monkeypatch):
    """The finalizer applies stored whole-step vetoes: the render that re-records on the last shape's winner waits
    for it, so it never records graphs on a tile a stored veto sends back."""
    _back_to_back(monkeypatch, bound = None, per_render = None)
    done = []

    def after():
        done.append(len(done))
        defer.request_refresh()

    defer.schedule(0, [lambda: 1, lambda: 1], None, before = lambda: 0, after = after)
    assert defer.render_begin() is False
    defer.render_end()
    assert defer.render_begin() is False and done == []
    defer.render_end()
    assert defer.render_begin() is True and done == [0]
    defer.render_end()
    assert defer.render_begin() is False
    defer.render_end()
    assert _wait_state("done")["trickled"] == 2


def test_a_scoped_cancel_releases_another_owner_s_staged_refresh(monkeypatch):
    """A failed load's rollback drops the last quota units: the winners another load staged re-record at once."""
    _back_to_back(monkeypatch, bound = None, per_render = None)
    defer.schedule(0, [lambda: 1], None, before = lambda: 0, after = lambda: None, owner = "a")
    defer.schedule(0, [lambda: 1, lambda: 1], None, before = lambda: 0, after = lambda: None, owner = "b")
    for _ in range(2):
        assert defer.render_begin() is False
        defer.render_end()
    with defer._COND:
        while defer._STATE["running"] or defer._STATE["quota"]:
            defer._COND.wait(0.05)
        assert defer._STATE["staged"] and defer._quota_units()
    defer.cancel(owner = "b")
    assert defer.render_begin() is True
    defer.render_end()


def test_an_idle_spell_runs_the_rest_and_re_records_at_once(monkeypatch):
    _back_to_back(monkeypatch, bound = None, per_render = None)
    raced = _env(monkeypatch, {})
    _image_load(0, _shapes(64, 96, 128))
    defer.render_begin()
    defer.render_end()
    assert defer.render_begin() is False and _raced_shapes(raced) == [64]
    monkeypatch.setenv(defer.IDLE_ENV, "0.05")  # the client pauses
    defer.render_end()
    _wait_state("done")
    assert _raced_shapes(raced) == [64, 96, 128]
    assert defer.render_begin() is True
    defer.render_end()
    assert defer.status()["drains"] == 0


def test_the_per_render_quota_never_runs_during_a_background_compile(monkeypatch):
    _back_to_back(monkeypatch, bound = None, per_render = None)
    raced = _env(monkeypatch, {})
    _image_load(0, _shapes(64, 96))
    compiling = [True]
    defer.render_begin()
    defer.render_end(busy = lambda: compiling[0])
    t0 = time.perf_counter()
    assert defer.render_begin() is False and time.perf_counter() - t0 < 0.5
    assert raced == []
    compiling[0] = False
    defer.render_end()
    assert defer.render_begin() is False and _raced_shapes(raced) == [64]
    defer.render_end()


def test_per_render_parses(monkeypatch):
    for raw, want in (("x", 1), ("-3", 0), ("", 1), (" 2 ", 2), ("0", 0)):
        monkeypatch.setenv(defer.PER_RENDER_ENV, raw)
        assert defer.per_render() == want


def test_back_to_back_renders_run_the_race_before_render_2(monkeypatch):
    _back_to_back(monkeypatch)
    release = threading.Event()

    def gate(n, m):
        assert release.wait(10)

    raced = _env(monkeypatch, {}, gate = gate)
    _image_load(0, [_rec(), _rec(96, 32)])
    t0 = time.perf_counter()
    assert defer.render_begin() is False
    assert time.perf_counter() - t0 < 0.5
    g8._defer_note_rows(0, *_call(4176))
    time.sleep(0.2)
    assert raced == [] and defer.status()["state"] == "pending"
    defer.render_end()
    # image 1's end starts the race; render 2 waits for all of it, then re-records
    out = []
    t = threading.Thread(target = lambda: out.append(defer.render_begin()))
    t.start()
    time.sleep(0.3)
    assert not out and defer.status()["drains"] == 1
    release.set()
    t.join(10)
    assert out == [True]
    assert [r[0] for r in raced] == [64, 64, 96, 96]
    st = defer.status()
    assert (
        st["state"] == "done" and st["won"] == 2 and st["pending_units"] == 0 and st["gave_up"] == 0
    )
    assert g8._cutlass_tile(0, *_call(4176)) == 8
    defer.render_end()
    assert defer.render_begin() is False
    defer.render_end()
    assert defer.status()["drains"] == 1


def test_the_drain_starts_when_image_1_ends_so_a_short_pause_absorbs_it(monkeypatch):
    """A brief pause after image 1 absorbs the race: image 2 neither waits nor runs Triton."""
    _back_to_back(monkeypatch)
    raced = _env(monkeypatch, {})
    _image_load(0, [_rec(), _rec(96, 32)])
    for _ in range(1):
        defer.render_begin()
        defer.render_end()
    _wait_state("done")
    assert len(raced) == 4
    t0 = time.perf_counter()
    assert defer.render_begin() is True
    assert time.perf_counter() - t0 < 0.5 and defer.status()["waits"] == 0
    defer.render_end()


def test_a_back_to_back_render_waits_for_the_race_not_for_idle_work(monkeypatch):
    _back_to_back(monkeypatch)
    ran = []

    def unit(name, s = 0.25):
        def run():
            time.sleep(s)
            ran.append(name)
            return 0

        return run

    defer.schedule(0, [unit("race")], None, before = lambda: 0, after = lambda: None, owner = 1)
    defer.schedule(
        0,
        [unit("check1"), unit("check2"), unit("check3")],
        None,
        before = lambda: 0,
        after = lambda: None,
        owner = 1,
        drain = False,
    )
    assert defer.render_begin() is False
    defer.render_end()
    t0 = time.perf_counter()
    defer.render_begin()
    waited = time.perf_counter() - t0
    assert ran == ["race"], ran
    assert waited < 0.6, waited
    assert defer.status()["pending_units"] == 4
    monkeypatch.setenv(defer.IDLE_ENV, "0")
    defer.render_end()
    deadline = time.perf_counter() + 10
    while len(ran) < 4 and time.perf_counter() < deadline:
        time.sleep(0.02)
    assert ran == ["race", "check1", "check2", "check3"], ran
    ran.clear()
    defer.schedule(
        0,
        [unit("c1", 0.3), unit("c2", 0.3)],
        None,
        before = lambda: 0,
        after = lambda: None,
        owner = 1,
        drain = False,
    )
    defer.render_begin()
    defer.render_end()
    time.sleep(0.1)
    t0 = time.perf_counter()
    defer.render_begin()
    assert time.perf_counter() - t0 < 0.45 and ran == ["c1"], ran
    defer.render_end()


def _held_race(monkeypatch):
    """Back to back, with the race's first unit held open until the returned event is set."""
    _back_to_back(monkeypatch)
    release, racing = threading.Event(), threading.Event()

    def gate(n, m):
        racing.set()
        assert release.wait(20)

    raced = _env(monkeypatch, {}, gate = gate)
    _image_load(0, [_rec(), _rec(96, 32)])
    return release, racing, raced


def _begin_in_thread(**kw):
    out = []
    t = threading.Thread(
        target = lambda: out.append((defer.render_begin(**kw), time.perf_counter())), daemon = True
    )
    t0 = time.perf_counter()
    t.start()
    return t, out, t0


def test_a_stuck_unit_never_holds_a_render_past_the_deadline(monkeypatch):
    """Drain and in-flight waits share one deadline; after it no render of this load waits again."""
    release, racing, raced = _held_race(monkeypatch)
    monkeypatch.setattr(defer, "_WAIT_MAX_S", 0.2)
    for _ in range(1):
        defer.render_begin()
        defer.render_end()
    assert racing.wait(10)
    try:
        t, out, t0 = _begin_in_thread()
        t.join(3)
        assert out, "render 2 is still blocked on the stuck race unit"
        assert out[0][1] - t0 < 2.0
        assert out[0][0] is False and g8._cutlass_tile(0, *_call(4176)) is None
        st = defer.status()
        assert st["gave_up"] == 1 and st["running"]
        defer.render_end()
        monkeypatch.setattr(defer, "_WAIT_MAX_S", 5.0)
        for _ in range(2):  # the unit is still stuck: later renders neither drain nor wait on it
            t0 = time.perf_counter()
            defer.render_begin()
            assert time.perf_counter() - t0 < 1.0
            st = defer.status()
            assert st["drains"] == 1 and st["gave_up"] == 1 and st["running"]
            defer.render_end()
    finally:
        release.set()


def test_a_cancel_releases_a_render_waiting_on_the_race(monkeypatch):
    """The generation's cancel event ends a drain / in-flight wait at once."""
    release, racing, raced = _held_race(monkeypatch)
    for _ in range(1):
        defer.render_begin()
        defer.render_end()
    assert racing.wait(10)
    cancel = threading.Event()
    try:
        t, out, t0 = _begin_in_thread(cancel = cancel)
        time.sleep(0.3)
        assert not out
        cancel.set()
        t.join(3)
        assert out and out[0][1] - t0 < 2.0
        assert defer.status()["gave_up"] == 0
        defer.render_end()
    finally:
        release.set()
    _wait_state("done")


def test_a_cancel_releases_a_render_waiting_on_an_idle_spell_unit(monkeypatch):
    """The same for #19308's own wait: a render arriving while an idle-spell unit runs."""
    release, racing = threading.Event(), threading.Event()

    def gate(n, m):
        racing.set()
        assert release.wait(20)

    _env(monkeypatch, {}, gate = gate)
    _image_load(0, [_rec()])
    defer.render_begin()
    defer.render_end()
    assert racing.wait(10)
    cancel = threading.Event()
    try:
        t, out, t0 = _begin_in_thread(cancel = cancel)
        time.sleep(0.3)
        assert not out
        cancel.set()
        t.join(3)
        assert out and out[0][1] - t0 < 2.0
        defer.render_end()
    finally:
        release.set()
    _wait_state("done")


def test_the_bound_is_configurable_and_0_waits_for_an_idle_spell(monkeypatch):
    _back_to_back(monkeypatch)
    monkeypatch.setenv(defer.MAX_RENDERS_ENV, "0")
    raced = _env(monkeypatch, {})
    _image_load(0, [_rec()])
    for _ in range(5):
        defer.render_begin()
        defer.render_end()
    time.sleep(0.2)
    assert (
        raced == [] and defer.status()["drains"] == 0
    )  # #19308's behaviour: only an idle spell runs it
    for bad, want in (("x", 0), ("-3", 0), ("", 0), (" 4 ", 4), ("1", 1)):
        monkeypatch.setenv(defer.MAX_RENDERS_ENV, bad)
        assert defer.max_renders() == want


def test_a_bound_of_2_runs_the_race_before_image_3(monkeypatch):
    _back_to_back(monkeypatch)
    monkeypatch.setenv(defer.MAX_RENDERS_ENV, "2")
    raced = _env(monkeypatch, {})
    _image_load(0, [_rec()])
    defer.render_begin()
    defer.render_end()
    assert defer.render_begin() is False
    time.sleep(0.2)
    assert raced == []
    defer.render_end()
    assert (
        defer.render_begin() is True and len(raced) == 2
    )  # image 2's end ran it, image 3 re-records
    defer.render_end()


def test_a_nested_pass_never_runs_the_race(monkeypatch):
    _back_to_back(monkeypatch)
    raced = _env(monkeypatch, {})
    _image_load(0, [_rec()])
    compiling = [True]  # keeps render 2's end from starting the drain
    for _ in range(2):
        defer.render_begin()
        defer.render_end(busy = lambda: compiling[0])
    compiling[0] = False
    defer._STATE["active"] = 1
    assert defer.render_begin() is False  # nested pass
    time.sleep(0.2)
    assert raced == [] and defer.status()["drains"] == 0
    defer.render_end()
    defer.render_end()
    _wait_state("done")
    assert len(raced) == 2 and defer.status()["drains"] == 1
    assert defer.render_begin() is True
    defer.render_end()


def test_the_bound_waits_for_a_background_compile(monkeypatch):
    _back_to_back(monkeypatch)
    raced = _env(monkeypatch, {})
    _image_load(0, [_rec()])
    compiling = [True]
    for _ in range(2):
        defer.render_begin()
        defer.render_end(busy = lambda: compiling[0])
    assert (
        defer.render_begin() is False
    )  # a compile is running: this render goes on, the next one asks again
    defer.render_end(busy = lambda: compiling[0])
    assert raced == [] and defer.status()["drains"] == 0
    compiling[0] = False
    assert defer.render_begin() is True and len(raced) == 2
    defer.render_end()


def test_an_idle_spell_restarts_the_back_to_back_count(monkeypatch):
    """A unit raced in an idle spell means the client is not back to back: the remaining shapes get the full bound."""
    release = threading.Event()

    def gate(n, m):
        if n == 96:
            assert release.wait(10)

    monkeypatch.setenv(defer.MAX_RENDERS_ENV, "2")
    raced = _env(monkeypatch, {}, gate = gate)
    _image_load(0, [_rec(), _rec(96, 32)])
    defer.render_begin()
    defer.render_end()
    deadline = time.perf_counter() + 10
    while [r[0] for r in raced] != [64, 64] and time.perf_counter() < deadline:
        time.sleep(0.01)
    assert defer._STATE["ended"] == 0
    release.set()
    _wait_state("done")
    assert defer.status()["drains"] == 0


@pytest.mark.parametrize("bound", ["", "0", "1"])
def test_an_idle_gap_still_runs_the_race_without_a_wait(monkeypatch, bound):
    """A pausing client (Studio UI) gets the race after image 1 with no render waiting, bound on or off."""
    monkeypatch.setenv(defer.MAX_RENDERS_ENV, bound)
    monkeypatch.setenv(defer.IDLE_ENV, "0.05")
    raced = _env(monkeypatch, {})
    _image_load(0, [_rec(), _rec(96, 32)])
    defer.render_begin()
    defer.render_end()
    _wait_state("done")
    assert [r[0] for r in raced] == [64, 64, 96, 96]
    t0 = time.perf_counter()
    assert defer.render_begin() is True
    assert time.perf_counter() - t0 < 0.5
    defer.render_end()
    st = defer.status()
    assert st["waits"] == 0 and st["won"] == 2
    assert st.get("drains", 0) == (1 if bound == "1" else 0)


def test_the_image_backend_hands_the_generation_cancel_to_the_wait(monkeypatch):
    from core.inference.diffusion import DiffusionBackend

    seen = []
    monkeypatch.setattr(defer, "render_begin", lambda cancel = None: seen.append(cancel) or False)
    backend = object.__new__(DiffusionBackend)
    backend._lock = threading.RLock()
    backend._state = types.SimpleNamespace(cuda_graphs = (), bg_compile = None)
    ev = threading.Event()
    with backend._int8_defer_render(ev):
        pass
    assert seen == [ev]
    src = __import__("inspect").getsource(DiffusionBackend.generate)
    assert "self._int8_defer_render(cancel)" in src


def test_a_new_load_asks_again_for_a_16384_row_race_an_unload_dropped(monkeypatch):
    monkeypatch.setenv(defer.IDLE_ENV, "600")
    table: dict = {}
    raced = _env(monkeypatch, table)
    _image_load(0, [_rec()])
    defer.render_begin()
    g8._defer_note_rows(0, *_call(4176))
    defer.render_end()
    defer.render_begin()
    a, w, xs, ws, bias = _call(16400)
    g8._huge_later(0, w, xs, ws, bias)
    g8.cancel_deferred_race()  # unload before the render ends: the queued race goes with it
    defer.render_end()
    assert raced == [(64, 512, False), (64, 4224, False)]
    _image_load(0, [_rec()])  # the same shape again, still waiting for its 16384-row point
    defer.render_begin()
    g8._huge_later(0, w, xs, ws, bias)
    defer.render_end()
    defer.render_begin()
    assert raced[2:] == [(64, 16384, False)] and g8._cutlass_tile(0, a, w, xs, ws, bias) == 2
    defer.render_end()
