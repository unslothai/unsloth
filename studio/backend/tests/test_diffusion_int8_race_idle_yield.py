# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A deferred CUTLASS race unit running in an idle spell gives way to a render that arrives (CPU, fakes only).

Before, only 16384-row units did: a shape or row-bucket unit (or the sm75 native race) that an idle spell started ran
to its end with the next render waiting (2.6 s on T4, 3.1 s on L4 for a whole-step pair that had stopped yielding).
Now it stops at its next timing check, nothing of the stopped race is published or stored, and it runs again in a
later idle spell. Back-to-back renders keep main's schedule exactly: each render's end still races one shape the next
render waits for. ``UNSLOTH_DIFFUSION_INT8_CUTLASS_RACE_IDLE=0`` runs idle-spell units to the end, as before."""

from __future__ import annotations

import contextlib
import threading
import time
import weakref

import pytest

from core.inference import diffusion_int8_cutlass as cut
from core.inference import diffusion_int8_cutlass_defer as defer
from core.inference import diffusion_int8_gemm as g8

torch = pytest.importorskip("torch")

_WINNERS = {512: None, 4096: 1, 4224: 8, 16384: 2}
# one timing slice of the fake race (the real ones check every <= ~30 ms of GPU work)
_SLICE_S = 0.005


def _cut_dicts():
    return [v for k, v in vars(g8).items() if k.startswith("_CUT_") and isinstance(v, dict)]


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
        "UNSLOTH_DIFFUSION_INT8_CUTLASS_RACE_IDLE",
        defer.HUGE_IDLE_ENV,
    ):
        monkeypatch.delenv(env, raising = False)
    monkeypatch.setenv(defer.IDLE_ENV, "600")
    # one shape per render end (the schedule these tests pin); the time budget: test_diffusion_int8_cutlass_quick_race.py
    monkeypatch.setenv(defer.QUOTA_S_ENV, "0")
    dicts = (*_cut_dicts(), cut._PROBED, cut._NATIVE_PLAN, cut._NATIVE_RACES, cut._NATIVE_DEFERRED)
    for d in dicts:
        d.clear()
    defer._reset_for_tests()
    yield
    defer._reset_for_tests()
    getattr(defer, "_AFTER_RENDER", []).clear()
    for d in dicts:
        d.clear()


class _W:
    def __init__(self, n, k):
        self.qdata = torch.zeros(n, k, dtype = torch.int8)
        self.scale = torch.ones(n, 1, dtype = torch.bfloat16)


def _rec(n = 64, k = 32):
    return (torch.nn.Linear(k, n, bias = False), ("v2", None, None, _W(n, k), True))


def _key(n = 64, k = 32):
    return g8._cut_key(n, k, torch.float32, torch.bfloat16, False)


def _call(
    m,
    n = 64,
    k = 32,
):
    return (
        torch.zeros(m, k, dtype = torch.int8),
        torch.zeros(n, k, dtype = torch.int8),
        torch.ones(m, dtype = torch.float32),
        torch.ones(n, dtype = torch.bfloat16),
        None,
    )


def _env(monkeypatch, table, race_s):
    """A card whose race of one point takes ``race_s[0]`` seconds in ``_SLICE_S`` timing slices, each followed by
    the race's own stop check (``cut._race_check``), as ``cut.time_us`` / ``cut.time_sustained_us`` do."""
    monkeypatch.setattr(g8, "cutlass_wanted", lambda cap: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index = None: (8, 9))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a_: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "device", lambda *a_: contextlib.nullcontext())
    monkeypatch.setattr(cut, "probed_tiles", lambda index: (1, 2, 8))
    monkeypatch.setattr(cut, "eligible", lambda *a_: True)
    monkeypatch.setattr(cut, "_stored_tiles", lambda index, fam: None)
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
    log = {"raced": [], "busy": [], "started": threading.Event()}

    def fake_race(index, w, ws, bias, xs_dt, today, m, *a_, **k_):
        log["started"].set()
        t0 = time.perf_counter()
        try:
            while time.perf_counter() - t0 < race_s[0]:
                time.sleep(_SLICE_S)
                cut._race_check()
        finally:
            log["busy"].append((t0, time.perf_counter()))
        log["raced"].append((int(w.shape[0]), m))
        return {"tile": _WINNERS[m], "us": {"8": 1.0, "today": 2.0}, "m": m}

    monkeypatch.setattr(cut, "race", fake_race)
    return log


def _image_load(index, recs):
    g8._CUT_TRITON_ON[index] = True
    with defer.allow():
        return g8._plan_or_defer(index, recs, True, False)


def _wait_state(*states, timeout = 20.0):
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        st = defer.status()
        if st["state"] in states and not st["running"]:
            return st
        time.sleep(0.01)
    raise AssertionError(f"deferred race stuck: {defer.status()}")


def _idle_spell(monkeypatch, states = ("done",)):
    monkeypatch.setenv(defer.IDLE_ENV, "0")
    with defer._COND:
        defer._COND.notify_all()
    st = _wait_state(*states)
    monkeypatch.setenv(defer.IDLE_ENV, "600")
    return st


def _render(rows = 4176, s = 0.0):
    """One outermost render; returns (refresh, seconds render_begin waited)."""
    t0 = time.perf_counter()
    refresh = defer.render_begin()
    waited = time.perf_counter() - t0
    g8._defer_note_rows(0, *_call(rows))
    if s:
        time.sleep(s)
    defer.render_end()
    return refresh, waited


def _start_idle_unit(monkeypatch, log):
    """Let an idle spell start a unit, then return once it is timing."""
    log["started"].clear()
    monkeypatch.setenv(defer.IDLE_ENV, "0.05")
    with defer._COND:
        defer._COND.notify_all()
    assert log["started"].wait(10)
    time.sleep(0.05)
    monkeypatch.setenv(defer.IDLE_ENV, "600")


def test_a_render_arriving_mid_idle_unit_stops_it_and_waits_one_slice(monkeypatch):
    monkeypatch.setenv(
        defer.PER_RENDER_ENV, "0"
    )  # no quota unit: the shape waits for an idle spell
    table: dict = {}
    race_s = [3.0]
    log = _env(monkeypatch, table, race_s)
    _image_load(0, [_rec()])
    _render()
    _start_idle_unit(monkeypatch, log)
    t0 = time.perf_counter()
    defer.render_begin()
    waited = time.perf_counter() - t0
    assert waited < 0.25, waited  # one timing slice, not the rest of the 3 s race
    st = defer.status()
    assert st["yields"] == 1 and st["pending_units"] >= 1 and not st["running"]
    # nothing of the stopped race is published or stored: the call keeps the pre-race kernel
    assert g8._cutlass_tile(0, *_call(4176)) is None
    assert _key() not in (g8._CUT_PLAN.get(0) or {})
    assert _key() not in (g8._CUT_DONE.get(0) or set())
    assert repr(_key()) not in (table.get("ck") or {})
    assert repr(_key()) not in (g8._CUT_RACES.get(0) or {})
    time.sleep(0.3)
    assert log["raced"] == [] and not defer.status()["running"]  # nothing races during the render
    defer.render_end()
    race_s[0] = 0.02
    _idle_spell(monkeypatch)
    assert log["raced"] == [(64, 512), (64, 4224)]
    assert table["ck"][repr(_key())] == {"512": None, "4224": 8, "16384": "unseen"}
    assert g8._cutlass_tile(0, *_call(4176)) == 8
    assert defer.render_begin() is True  # re-records its CUDA graphs on the winner
    defer.render_end()


def test_after_a_pause_the_next_render_never_waits_on_an_idle_unit(monkeypatch):
    """A pausing client: render 1's end races one shape (main's quota), the idle spell starts the next, and the next
    request stops it within a slice."""
    table: dict = {}
    race_s = [0.02]
    log = _env(monkeypatch, table, race_s)
    _image_load(0, [_rec(), _rec(96, 32), _rec(128, 32)])
    _render()
    with defer._COND:
        while defer._STATE["running"] or defer._STATE["quota"]:
            defer._COND.wait(0.05)
    race_s[0] = 5.0
    waits = []
    for _ in range(3):
        _start_idle_unit(monkeypatch, log)
        _, waited = _render()
        waits.append(waited)
    assert max(waits) < 0.25, waits
    assert defer.status()["yields"] == 3
    assert sorted({n for n, _m in log["raced"]}) == [
        64
    ]  # the quota shape only; the rest wait for a long spell


def _schedule(monkeypatch, race_idle):
    if race_idle is not None:
        monkeypatch.setenv("UNSLOTH_DIFFUSION_INT8_CUTLASS_RACE_IDLE", race_idle)
    else:
        monkeypatch.delenv("UNSLOTH_DIFFUSION_INT8_CUTLASS_RACE_IDLE", raising = False)
    for d in _cut_dicts():
        d.clear()
    defer._reset_for_tests()
    log = _env(monkeypatch, {}, [0.05])
    _image_load(0, [_rec(), _rec(96, 32), _rec(128, 32)])
    served, waited = [], []
    for _ in range(6):
        t0 = time.perf_counter()
        defer.render_begin()
        waited.append(time.perf_counter() - t0 > 0.04)
        served.append(g8._cutlass_tile(0, *_call(4176)))
        g8._defer_note_rows(0, *_call(4176))
        defer.render_end()
    _wait_state("done")
    st = defer.status()
    return (
        served,
        waited,
        [n for n, _m in log["raced"]],
        {k: st[k] for k in ("raced", "won", "waits", "trickled", "drains")},
    )


def test_back_to_back_renders_keep_main_s_schedule(monkeypatch):
    """Never idle: the same renders wait, the same shapes race in the same order and the winner serves from the same
    render with the switch on (default) and off (main)."""
    on = _schedule(monkeypatch, None)
    off = _schedule(monkeypatch, "0")
    assert on == off, (on, off)
    served, waited, raced, st = on
    assert waited == [False, True, True, True, False, False]
    assert served[0] is None and served[1] == 8
    assert st["trickled"] == 3 and st["drains"] == 0


def test_the_kill_switch_runs_an_idle_unit_to_the_end(monkeypatch):
    monkeypatch.setenv("UNSLOTH_DIFFUSION_INT8_CUTLASS_RACE_IDLE", "0")
    monkeypatch.setenv(defer.PER_RENDER_ENV, "0")
    log = _env(monkeypatch, {}, [0.4])
    _image_load(0, [_rec()])
    _render()
    _start_idle_unit(monkeypatch, log)
    _, waited = _render()
    assert waited > 0.2 and defer.status()["yields"] == 0


def test_an_opt_in_drain_still_waits_for_the_whole_race(monkeypatch):
    """``MAX_RENDERS`` > 0: the render that drains waits for the race; its units never give way to it."""
    monkeypatch.setenv(defer.MAX_RENDERS_ENV, "1")
    monkeypatch.setenv(defer.PER_RENDER_ENV, "0")
    log = _env(monkeypatch, {}, [0.1])
    _image_load(0, [_rec(), _rec(96, 32)])
    _render()
    defer.render_begin()
    assert sorted({n for n, _m in log["raced"]}) == [64, 96]
    assert defer.status()["yields"] == 0
    defer.render_end()


def test_a_row_bucket_race_gives_way_and_is_retried(monkeypatch):
    """``_live_unit_run``: an idle-spell live race of a new bucket stops for a render, records nothing, stays queued."""
    key = _key(3072, 3072)
    g8._CUT_PLAN[0] = {key: {512: None, 4096: 1}}
    monkeypatch.setattr(torch.cuda, "device", lambda *a_: contextlib.nullcontext())
    monkeypatch.setattr(
        torch, "Generator", lambda *a_, **k_: type("G", (), {"manual_seed": lambda self, s: self})()
    )
    zeros = torch.zeros
    for name in ("randint", "rand", "randn"):
        monkeypatch.setattr(torch, name, lambda *a_, **k_: zeros(4))
    stops = []

    def live_row_race(index, a, w, xs, ws, bias):
        g8._CUT_LIVE.setdefault(index, set()).add((key, 4224))
        try:
            for i in range(200):
                if i == 3:
                    with defer._COND:
                        defer._STATE["active"] = 1  # a render arrives
                time.sleep(0.001)
                cut._race_check()
        except Exception:  # noqa: BLE001 - ``_live_row_race`` swallows a failed race
            stops.append(1)
            return

    monkeypatch.setattr(g8, "_live_row_race", live_row_race)
    assert g8._live_unit_run(0, key, 4224, 3072, 3072) is False
    assert stops == [1]
    assert (key, 4224) not in (g8._CUT_LIVE.get(0) or set())
    assert 4224 not in g8._CUT_PLAN[0][key]
    with defer._COND:
        defer._STATE["active"] = 0
    monkeypatch.setenv("UNSLOTH_DIFFUSION_INT8_CUTLASS_RACE_IDLE", "0")
    stops.clear()
    assert g8._live_unit_run(0, key, 4224, 3072, 3072) == 0  # the kill switch never stops it
    assert stops == []


class _Wq:
    is_cuda = True
    device = torch.device("cuda", 0)

    def __init__(self, n, k):
        self.shape = (n, k)


def test_a_native_shape_race_gives_way_and_is_retried(monkeypatch):
    """``_native_defer_unit`` (sm75): a stopped race leaves no plan entry and keeps the shape queued."""
    monkeypatch.setattr(torch.cuda, "device", lambda *a_: contextlib.nullcontext())
    w = _Wq(3072, 3072)
    key = (0, 3072, 3072)
    cut._NATIVE_DEFERRED[key] = 1
    arrive = [True]

    def native_prepare(weight_q, x_dtype, has_bias):
        try:
            cut._NATIVE_PLAN[key] = {}
            cut._NATIVE_RACES.setdefault(key, {})[512] = {"tile": None}
            for i in range(200):
                if i == 3 and arrive[0]:
                    with defer._COND:
                        defer._STATE["active"] = 1
                time.sleep(0.001)
                cut._race_check()
            cut._NATIVE_PLAN[key] = {512: None, 4096: 2}
        except Exception:  # noqa: BLE001 - as ``native_prepare``
            return

    monkeypatch.setattr(cut, "native_prepare", native_prepare)
    assert cut._native_defer_unit(key, weakref.ref(w), torch.float16) is False
    assert key not in cut._NATIVE_PLAN and key not in cut._NATIVE_RACES
    assert cut._NATIVE_DEFERRED.get(key) == 1
    with defer._COND:
        defer._STATE["active"] = 0
    arrive[0] = False
    assert cut._native_defer_unit(key, weakref.ref(w), torch.float16) == 1
    assert cut._NATIVE_PLAN[key] == {512: None, 4096: 2} and key not in cut._NATIVE_DEFERRED


def test_the_whole_step_check_always_gives_way(monkeypatch):
    """Before, a pair interrupted ``_STEP_YIELDS`` times ignored renders and held the next one for its ~4 s."""
    seen = []
    monkeypatch.setattr(torch.cuda, "device", lambda *a_: contextlib.nullcontext())
    monkeypatch.setattr(g8, "_step_mix", lambda index: [(_key(), 4224, 8, 10)])
    monkeypatch.setattr(g8, "_step_stored", lambda index, sig: None)

    def step_pair(
        index,
        mix,
        cutlass_first,
        yields = True,
    ):
        seen.append(yields)
        return {}

    monkeypatch.setattr(g8, "_step_pair", step_pair)
    state = {"sig": None, "pairs": [], "mhz": [], "w": [], "done": False, "left": cut._STEP_PAIRS}
    for _ in range(cut._STEP_YIELDS + 2):
        assert g8._step_unit(0, state, None) is False
    assert seen and all(seen), seen


def test_quota_and_drain_units_time_exactly_as_before(monkeypatch):
    """A render's quota unit (and an opt-in drain) is waited for: it gets no stop, so its timings take no extra syncs."""
    with defer._COND:
        defer._STATE.update(trickle = True, drain = False)
    assert defer.unit_stop() is None
    with defer._COND:
        defer._STATE.update(trickle = False, drain = True)
    assert defer.unit_stop() is None
    with defer._COND:
        defer._STATE.update(trickle = False, drain = False)
    assert defer.unit_stop() is not None
    monkeypatch.setenv("UNSLOTH_DIFFUSION_INT8_CUTLASS_RACE_IDLE", "0")
    assert defer.unit_stop() is None


def test_an_unload_stops_an_idle_unit_without_counting_a_yield():
    class _Job:
        cancelled = True

    with defer._COND:
        defer._STATE.update(trickle = False, drain = False, job = _Job())
    stop = defer.unit_stop()
    assert stop() and stop.fired
    assert defer.status()["yields"] == 0
    with defer._COND:
        defer._STATE["job"] = None
