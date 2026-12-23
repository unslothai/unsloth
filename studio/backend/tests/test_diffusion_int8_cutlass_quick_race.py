# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Quick deferred CUTLASS races (CPU, fakes only).

On an L4 a deferred race unit of one FLUX.3 klein weight shape took 5.7 s, 80% of it the sustained timings of its two
large race points, and since #21047 one ran at the end of each render: renders 2-5 (L4) / 2-7 (A100-40, FLUX.2 klein)
of a back-to-back client waited 2-5.6 s each. A deferred image race now takes a wide short-timing win without the
sustained timings, runs eagerly between renders, gives way to every render, and keeps the race points it finished."""

from __future__ import annotations

import contextlib
import threading
import time

import pytest

from core.inference import diffusion_int8_cutlass as cut
from core.inference import diffusion_int8_cutlass_defer as defer
from core.inference import diffusion_int8_gemm as g8

torch = pytest.importorskip("torch")


@pytest.fixture(autouse = True)
def _clean(monkeypatch):
    for env in (
        cut.SUSTAINED_ENV,
        cut.PAIRED_ENV,
        defer.DEFER_ENV,
        defer.MAX_RENDERS_ENV,
        defer.PER_RENDER_ENV,
        defer.RACE_IDLE_ENV,
        "UNSLOTH_DIFFUSION_INT8_CUTLASS_QUICK_RACE",
        "UNSLOTH_DIFFUSION_INT8_CUTLASS_FIRST_WAIT_S",
        "UNSLOTH_DIFFUSION_INT8_CUTLASS_RENDER_CHECK",
    ):
        monkeypatch.delenv(env, raising = False)
    monkeypatch.setenv(defer.IDLE_ENV, "600")  # no idle spell: only render ends race
    cut._PAIRED_ROWS.clear()
    cut._CLOCK_STABLE.clear()
    g8._CUT_PARTIAL.clear()
    defer._reset_for_tests()
    yield
    defer._reset_for_tests()
    cut._PAIRED_ROWS.clear()
    cut._CLOCK_STABLE.clear()


def _race_env(monkeypatch, short: dict, sustained_us: dict):
    """A race whose short timings are ``short`` and back-to-back timings ``sustained_us``; returns the sustained calls."""
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda i = None: (8, 9))
    monkeypatch.setattr(cut, "probed_tiles", lambda i: (0, 1))
    monkeypatch.setattr(cut, "has_kernel", lambda *a: True)
    monkeypatch.setattr(cut, "eligible", lambda *a: True)
    monkeypatch.setattr(cut, "clock_stable", lambda i: False)
    monkeypatch.setattr(cut, "_clock_note", lambda *a: None)
    monkeypatch.setattr(torch.cuda, "device", lambda d: contextlib.nullcontext())
    monkeypatch.setattr(cut, "time_us", lambda fns, **k: {n: short[n] for n in fns})
    calls = []

    def fake_sustained(fns, **k):
        calls.append(sorted(map(str, fns)))
        return {n: sustained_us[n] for n in fns}

    monkeypatch.setattr(cut, "time_sustained_us", fake_sustained)
    return calls


def _race(m):
    w = torch.zeros(64, 64, dtype = torch.int8)
    ws = torch.ones(64, dtype = torch.bfloat16)
    return cut.race(0, w, ws, None, torch.bfloat16, lambda *a: None, m)


# L4, FLUX.3 klein 3072x3072 at 4224 rows: short 573 us today vs 467 us tile 5 (an 18% short win)
WIDE = {"today": 100.0, 0: 81.0, 1: 84.0}
# sustained: tile 1 is the faster of the two, and both still beat today's path
SUST = {"today": 110.0, 0: 101.0, 1: 99.0}


def test_a_deferred_race_takes_a_wide_short_win_without_sustained_timings(monkeypatch):
    calls = _race_env(monkeypatch, WIDE, SUST)
    with cut.quick_scope():
        r = _race(max(cut._RACE_M))
    assert calls == []  # the 2 s a race point of sustained timings is skipped
    assert r["tile"] == 0 and r["sustained"] is False and r["quick"] is True


def test_a_thin_short_win_is_still_timed_sustained(monkeypatch):
    calls = _race_env(
        monkeypatch, {"today": 100.0, 0: 95.0, 1: 97.0}, {"today": 110.0, 0: 115.0, 1: 114.0}
    )
    with cut.quick_scope():
        r = _race(max(cut._RACE_M))
    assert calls == [["0", "1", "today"]]
    assert r["tile"] is None and r["sustained"] is True and "quick" not in r


def test_a_load_time_race_stays_sustained(monkeypatch):
    """Outside a deferred unit (video loads, ``DEFER=0``) nothing checks the whole step afterwards: as before."""
    calls = _race_env(monkeypatch, WIDE, SUST)
    r = _race(max(cut._RACE_M))
    assert calls == [["0", "1", "today"]] and r["tile"] == 1 and "quick" not in r
    assert not cut.quick_on()


def test_the_kill_switch_restores_sustained_timings(monkeypatch):
    calls = _race_env(monkeypatch, WIDE, SUST)
    monkeypatch.setenv(cut.QUICK_RACE_ENV, "0")
    with cut.quick_scope():
        assert not cut.quick_on()
        r = _race(max(cut._RACE_M))
    assert calls == [["0", "1", "today"]] and r["tile"] == 1


@pytest.mark.parametrize("why", ["huge", "paired", "small"])
def test_huge_paired_and_small_races_are_unchanged(monkeypatch, why):
    calls = _race_env(monkeypatch, WIDE, SUST)
    monkeypatch.setattr(cut, "paired_cost_us", lambda fns, base: {n: SUST[n] for n in fns})
    m = max(cut._RACE_M)
    if why == "huge":
        m = cut._RACE_M_HUGE
    elif why == "paired":
        cut._PAIRED_ROWS[0] = True
    else:
        m = min(cut._RACE_M)
    with cut.quick_scope():
        r = _race(m)
    if why == "small":
        assert (
            calls == [] and r["tile"] == 0 and "quick" not in r
        )  # never sustained below 1024 rows
    else:
        assert calls == [["0", "1", "today"]] and "quick" not in r


def test_the_scope_nests_and_is_per_thread():
    seen = []
    with cut.quick_scope():
        with cut.quick_scope():
            assert cut.quick_on()
        assert cut.quick_on()
        t = threading.Thread(target = lambda: seen.append(cut.quick_on()))
        t.start()
        t.join()
    assert not cut.quick_on() and seen == [False]


def test_quick_verdicts_are_keyed_apart(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index: (8, 9))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index: "NVIDIA L4")
    monkeypatch.setattr(g8, "_card_power_limit_w", lambda index: "72")
    monkeypatch.setattr(g8, "_card_driver", lambda: "580")
    monkeypatch.setattr(g8, "_sources_digest", lambda lib: "d")
    monkeypatch.setattr(cut, "library_path", lambda: None)
    on = g8._cut_cache_key(0)
    monkeypatch.setenv(cut.QUICK_RACE_ENV, "0")
    off = g8._cut_cache_key(0)
    assert on and off and on != off and "quick=True" in on


def test_the_deferred_unit_races_in_the_quick_scope(monkeypatch):
    seen = []

    @contextlib.contextmanager
    def hold(index):
        yield True

    import core.inference.diffusion_cuda_graph as cg

    monkeypatch.setattr(cg, "hold_device_off_capture", hold)
    monkeypatch.setattr(torch.cuda, "device", lambda d: contextlib.nullcontext())
    monkeypatch.setattr(
        g8, "_cutlass_plan", lambda *a, **k: seen.append(cut.quick_on()) or {"k": {}}
    )
    assert g8._defer_unit(0, None, ("v2",), "k", None) == 1
    assert seen == [True] and not cut.quick_on()


def _cut_dicts():
    """Every per-device ``_CUT_*`` dict of the gemm module (``test_diffusion_int8_state_resets``)."""
    return [v for k, v in vars(g8).items() if k.startswith("_CUT_") and isinstance(v, dict)]


def _units(
    n,
    s,
    log,
    done = None,
):
    """``n`` units of ``s`` seconds of device work each, checking the unit's stop every 10 ms as a race does."""

    def unit(i):
        def run():
            stop = defer.unit_stop()
            t0 = time.perf_counter()
            while time.perf_counter() - t0 < s:
                time.sleep(0.01)
                if stop is not None and stop():
                    return False
            log.append(i)
            return 1

        return run

    return [unit(i) for i in range(n)]


def _wait_idle():
    with defer._COND:
        while defer._STATE["running"]:
            defer._COND.wait(0.02)


def _client(renders, render_s, gap_s):
    """A back-to-back client: (render_begin wait s, refresh) per render."""
    out = []
    for _ in range(renders):
        t = time.perf_counter()
        refresh = defer.render_begin()
        out.append((time.perf_counter() - t, refresh))
        time.sleep(render_s)
        defer.render_end()
        time.sleep(gap_s)
    return out


def test_no_render_waits_on_an_eager_race_and_it_still_finishes(monkeypatch):
    """Four 0.15 s shapes, renders of 0.3 s with 0.25 s gaps (a back-to-back client's ~1 s gaps, scaled): every render
    starts within one timing slice, the race finishes between renders, graphs re-record once."""
    monkeypatch.setenv(defer.FIRST_WAIT_ENV, "0")  # #21598's schedule: no render waits
    log: list = []
    defer.schedule(
        0, _units(4, 0.15, log), None, before = lambda: True, after = lambda: None, owner = "a"
    )
    assert defer.eager(0, "a")
    got = _client(12, 0.3, 0.25)
    waits = [w for w, _ in got]
    assert max(waits) < 0.08, waits  # one 10 ms check slice, never a shape
    assert sorted(log) == [0, 1, 2, 3]
    assert [r for _, r in got].count(True) == 1  # winners re-record once, after the last shape
    st = defer.status()
    assert st["state"] == "done" and st["trickled"] == 0 and st["waits"] <= len(got)


def test_a_render_arriving_mid_shape_stops_it_and_the_shape_runs_again(monkeypatch):
    monkeypatch.setenv(defer.FIRST_WAIT_ENV, "0")  # #21598's schedule: no render waits
    log: list = []
    defer.schedule(0, _units(1, 0.5, log), None, before = lambda: True, after = lambda: None, owner = "a")
    assert defer.eager(0, "a")
    defer.render_begin()
    defer.render_end()
    time.sleep(0.1)  # the unit is timing
    t = time.perf_counter()
    defer.render_begin()
    assert time.perf_counter() - t < 0.08 and log == []
    assert defer.status()["yields"] == 1
    defer.render_end()
    _wait_idle()
    deadline = time.perf_counter() + 5
    while log != [0] and time.perf_counter() < deadline:
        time.sleep(0.02)
    assert log == [0]


@pytest.mark.parametrize(
    "env",
    [
        ("UNSLOTH_DIFFUSION_INT8_CUTLASS_QUICK_RACE", "0"),
        ("UNSLOTH_DIFFUSION_INT8_CUTLASS_RACE_IDLE", "0"),
    ],
)
def test_the_switches_restore_one_quota_shape_per_render(monkeypatch, env):
    monkeypatch.setenv(*env)
    log: list = []
    defer.schedule(
        0, _units(2, 0.05, log), None, before = lambda: True, after = lambda: None, owner = "a"
    )
    assert not defer.eager(0, "a")
    defer.render_begin()
    defer.render_end()
    t = time.perf_counter()
    defer.render_begin()  # waits for its quota shape, as on main
    assert log == [0] and time.perf_counter() - t > 0.03
    defer.render_end()


def test_an_image_load_s_race_runs_eagerly(monkeypatch):
    got = {}
    monkeypatch.setattr(defer, "schedule", lambda *a, **k: got.update(owner = k.get("owner")))
    monkeypatch.setattr(defer, "eager", lambda index, owner = None: got.update(eager = (index, owner)))
    monkeypatch.setattr(defer, "allowed", lambda: True)
    monkeypatch.setattr(cut, "mode", lambda: "auto")
    monkeypatch.setattr(cut, "family", lambda cap: 80)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda i = None: (8, 9))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(g8, "cutlass_wanted", lambda cap: True)
    monkeypatch.setattr(g8, "_cut_misses", lambda index, recs: ([], [(None, ("v2",), ("k",))]))
    g8._CUT_DEFER_KEYS.pop(7, None)
    try:
        g8._plan_or_defer(7, [object()], True, False, None)
    finally:
        for d in _cut_dicts():
            d.pop(7, None)
    assert got["eager"] == (7, got["owner"])


def test_a_stopped_quick_unit_keeps_its_finished_race_points(monkeypatch):
    """The 512-row point finished, the 4096-row one gave way: the retry races only the 4096-row point."""
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index = None: (8, 9))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a_: None)
    monkeypatch.setattr(g8, "cutlass_wanted", lambda cap: True)
    monkeypatch.setattr(cut, "probed_tiles", lambda index: (1, 2))
    monkeypatch.setattr(g8, "_cut_cache_key", lambda index: "ck")
    table: dict = {}
    monkeypatch.setattr(g8, "_cut_cache_read", lambda: dict(table))
    monkeypatch.setattr(g8, "_cut_cache_write", lambda t: table.update(t))
    monkeypatch.setattr(g8, "_xs_dtype", lambda *a_: torch.float32)
    to = torch.Tensor.to
    monkeypatch.setattr(
        torch.Tensor,
        "to",
        lambda self, *a_, **k_: self
        if a_ and isinstance(a_[0], torch.device)
        else to(self, *a_, **k_),
    )
    monkeypatch.setenv(cut.HUGE_RACE_ENV, "0")
    monkeypatch.setenv(cut.ROW_RACE_ENV, "0")
    raced, stop = [], [True]

    def fake_race(index, w, ws, bias, xs_dt, today, m, *a_, **k_):
        if m >= 1024 and stop[0]:
            raise cut.RaceYield()
        raced.append(m)
        return {"tile": 1, "us": {"1": 1.0, "today": 2.0}, "m": m}

    monkeypatch.setattr(cut, "race", fake_race)
    lin = torch.nn.Linear(32, 64, bias = False)

    class W:
        qdata = torch.zeros(64, 32, dtype = torch.int8)
        scale = torch.ones(64, 1, dtype = torch.bfloat16)

    rec = ("v2", None, None, W(), True)
    for d in _cut_dicts():
        d.pop(0, None)
    try:
        with cut.quick_scope():
            assert g8._cutlass_plan(0, [(lin, rec)], True) == {}
            assert raced == [512] and len(g8._CUT_PARTIAL) == 1
            g8._CUT_DONE.get(0, set()).clear()  # as ``_defer_unit`` does after a stop
            stop[0] = False
            plan = g8._cutlass_plan(0, [(lin, rec)], True)
        assert raced == [512, 4096] and list(plan.values()) == [{512: 1, 4096: 1}]
        assert g8._CUT_PARTIAL == {}
    finally:
        for d in _cut_dicts():
            d.pop(0, None)


def test_a_quick_unit_gives_way_inside_the_first_tile_probe(monkeypatch):
    """A fresh card's first unit probes every tile first (1.2 s on A100-40, not stoppable: render 2 waited 1176 ms).
    It now gives way between tiles and keeps the tiles it probed."""
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda i = None: (8, 0))
    monkeypatch.setattr(cut, "library", lambda: object())
    monkeypatch.setattr(cut, "tiles", lambda fam: ((1,), (2,), (3,)))
    monkeypatch.setattr(cut, "_stored_tiles", lambda index, fam: None)
    monkeypatch.setattr(cut, "_store_tiles", lambda *a: None)
    monkeypatch.setattr(cut, "_alloc_failures", lambda index: 0)
    probed = []
    monkeypatch.setattr(cut, "_probe_tile", lambda index, fam, t, pairs: probed.append(t) or t != 1)
    cut._PROBED.pop(9, None)
    cut._PROBE_PARTIAL.pop(9, None)
    fire = iter([False, True])
    try:
        with cut.quick_scope(), cut.race_stop(lambda: next(fire, True)):
            with pytest.raises(cut.RaceYield):
                cut.probed_tiles(9)
        assert probed == [0] and 9 not in cut._PROBED
        assert cut.probed_tiles(9) == (0, 2) and probed == [
            0,
            1,
            2,
            1,
        ]  # the failed tile is probed again, as before
    finally:
        cut._PROBED.pop(9, None)
        cut._PROBE_PARTIAL.pop(9, None)


@pytest.mark.parametrize("known", [None, (1,)])
def test_the_idle_check_gives_way_between_cutlass_tiles(monkeypatch, known):
    """RTX 3060, new install: every tile in one go took 1.4 s, and Generate waited for it. The check on idle time now
    stops between tiles, keeps them, and ``probed_tiles`` runs none of them again."""
    from core.inference import diffusion_native_w8a8_cuda as native
    from core.inference.diffusion_triton_build import CheckStopped, stoppable

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda i = None: (8, 6))
    monkeypatch.setattr(g8, "_cutlass_settled", lambda index, probe = True: ((0,), (2,)))
    monkeypatch.setattr(cut, "library", lambda: object())
    monkeypatch.setattr(cut, "tiles", lambda fam: ((1,), (2,), (3,)))
    monkeypatch.setattr(cut, "_stored_tiles", lambda index, fam: known)
    monkeypatch.setattr(cut, "_store_tiles", lambda *a: None)
    monkeypatch.setattr(cut, "_alloc_failures", lambda index: 0)
    probed = []
    monkeypatch.setattr(cut, "_probe_tile", lambda index, fam, t, pairs: probed.append(t) or True)
    cut._PROBED.pop(9, None)
    cut._PROBE_PARTIAL.pop(9, None)
    try:
        native._probe_cutlass_tiles(
            9
        )  # outside the idle check: ``probed_tiles`` does it in one go, as before
        assert not probed
        fire = iter([False, False, True])
        with stoppable(lambda: next(fire, True)):
            if known is not None:  # a returning card has nothing to check
                native._probe_cutlass_tiles(9)
                assert not probed and cut.probed_tiles(9) == known
                return
            with pytest.raises(CheckStopped):
                native._probe_cutlass_tiles(9)
        assert probed == [0, 1] and 9 not in cut._PROBED
        with stoppable(lambda: False):
            native._probe_cutlass_tiles(9)
        assert cut.probed_tiles(9) == (0, 1, 2) and probed == [0, 1, 2]
    finally:
        cut._PROBED.pop(9, None)
        cut._PROBE_PARTIAL.pop(9, None)


def test_an_oom_before_a_give_way_still_voids_the_resumed_probe(monkeypatch):
    """Tile 0 runs out of memory, the unit gives way, the resumed probe's confirmation passes: the verdict is not
    kept, as when the probe runs in one go, and the next call probes again."""
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda i = None: (8, 0))
    monkeypatch.setattr(cut, "library", lambda: object())
    monkeypatch.setattr(cut, "tiles", lambda fam: ((1,), (2,)))
    monkeypatch.setattr(cut, "_stored_tiles", lambda index, fam: None)
    stored = []
    monkeypatch.setattr(cut, "_store_tiles", lambda *a: stored.append(a))
    ooms = [0]
    monkeypatch.setattr(cut, "_alloc_failures", lambda index: ooms[0])
    first = [True]

    def probe(index, fam, t, pairs):
        if t == 0 and first[0]:
            first[0] = False
            ooms[0] += 1
            return False
        return True

    monkeypatch.setattr(cut, "_probe_tile", probe)
    cut._PROBED.pop(9, None)
    cut._PROBE_PARTIAL.pop(9, None)
    fire = iter([False, True])
    try:
        with cut.quick_scope(), cut.race_stop(lambda: next(fire, True)):
            with pytest.raises(cut.RaceYield):
                cut.probed_tiles(9)
        assert cut.probed_tiles(9) == (1,)
        assert 9 not in cut._PROBED and stored == []
        assert cut.probed_tiles(9) == (0, 1)
    finally:
        cut._PROBED.pop(9, None)
        cut._PROBE_PARTIAL.pop(9, None)


def test_the_render_after_the_first_image_waits_once_for_the_whole_quick_race(monkeypatch):
    """Back-to-back HTTP gaps (~0.14 s) finished the race only after 13 renders: render 2 now waits for it once (four
    0.15 s shapes), the shapes run to the end without giving way, and no later render waits."""
    monkeypatch.setenv(defer.FIRST_WAIT_ENV, "4")
    log: list = []
    defer.schedule(
        0, _units(4, 0.15, log), None, before = lambda: True, after = lambda: None, owner = "a"
    )
    assert defer.eager(0, "a")
    got = _client(6, 0.05, 0.02)
    waits = [w for w, _ in got]
    assert 0.5 < waits[1] < 1.5, waits  # the whole race, once
    assert max(waits[2:]) < 0.05 and log == [0, 1, 2, 3]
    assert (
        got[1][1] is True and [r for _, r in got].count(True) == 1
    )  # render 2 re-records on the winners
    assert defer.status()["yields"] == 0


def test_the_wait_ends_at_the_budget_and_the_rest_never_makes_a_render_wait(monkeypatch):
    monkeypatch.setenv(defer.FIRST_WAIT_ENV, "0.4")
    log: list = []
    defer.schedule(
        0, _units(6, 0.15, log), None, before = lambda: True, after = lambda: None, owner = "a"
    )
    assert defer.eager(0, "a")
    got = _client(10, 0.1, 0.2)
    waits = [w for w, _ in got]
    assert (
        waits[1] < 0.4 + 0.08
    ), waits  # the budget counts from the first image's end, plus one check slice
    assert max(waits[2:]) < 0.08, waits
    assert sorted(log) == list(range(6))


def test_no_budget_keeps_the_no_wait_schedule(monkeypatch):
    monkeypatch.setenv(defer.FIRST_WAIT_ENV, "0")
    log: list = []
    defer.schedule(0, _units(2, 0.3, log), None, before = lambda: True, after = lambda: None, owner = "a")
    assert defer.eager(0, "a")
    got = _client(2, 0.05, 0.02)
    assert max(w for w, _ in got) < 0.08


def test_a_starved_race_still_finishes_within_a_bounded_number_of_renders(monkeypatch):
    """RTX 4090, back-to-back: every eager unit gave way and the race never finished (#21598). Two give-ways in a row
    pace the job: each later render waits for one more unit (within the budget) until the race is done."""
    monkeypatch.setenv(defer.FIRST_WAIT_ENV, "0.2")  # the first wait covers about one 0.15 s shape
    log: list = []
    defer.schedule(
        0, _units(6, 0.15, log), None, before = lambda: True, after = lambda: None, owner = "a"
    )
    assert defer.eager(0, "a")
    got = _client(16, 0.05, 0.01)  # gaps far shorter than a shape
    waits = [w for w, _ in got]
    assert sorted(log) == list(range(6)), (log, waits)
    assert max(waits) < 0.2 + 0.1, waits  # never past the budget (plus one check slice)
    done = next(i for i, (_, r) in enumerate(got) if r)  # the render that re-records on the winners
    assert done <= 10, (done, waits)
    assert (
        max(waits[done + 1 :]) < 0.05
    )  # the render that re-records may be the one that waited for the last shape


def test_an_idle_gap_session_finishes_without_pacing(monkeypatch):
    monkeypatch.setenv(defer.FIRST_WAIT_ENV, "0.2")
    log: list = []
    defer.schedule(0, _units(4, 0.1, log), None, before = lambda: True, after = lambda: None, owner = "a")
    assert defer.eager(0, "a")
    got = _client(4, 0.05, 0.6)  # idle gaps longer than the race
    assert sorted(log) == [0, 1, 2, 3] and max(w for w, _ in got) < 0.25
    assert defer.status()["yields"] == 0


def test_a_shape_longer_than_the_budget_still_finishes(monkeypatch):
    """A 16384-row point is timed sustained even in a quick unit (a batch of 4 images at 1024^2 is 16-18k rows) and
    starts over when it gives way: with a fixed budget shorter than one such shape, every render waited the whole budget
    and the race never ended. A paced render now waits for one whole shape and never cuts it: no wait is longer than
    one shape, and once paced no shape gives way again."""
    monkeypatch.setenv(defer.FIRST_WAIT_ENV, "0.2")
    log: list = []
    defer.schedule(
        0, _units(3, 0.35, log), None, before = lambda: True, after = lambda: None, owner = "a"
    )
    assert defer.eager(0, "a")
    got = _client(16, 0.05, 0.01)
    waits = [w for w, _ in got]
    assert sorted(log) == [0, 1, 2], (log, waits)
    done = next(i for i, (_, r) in enumerate(got) if r)
    assert done <= 12, (done, waits)
    assert max(waits) < 0.35 + 0.1, waits  # one shape at most (plus one check slice)
    assert max(waits[done + 1 :]) < 0.05
    # all the waits together: the three shapes once plus the first wait's 0.2 s budget (and check slices)
    assert sum(waits) < 3 * 0.35 + 0.2 + 0.25, waits


def test_no_render_waits_out_a_budget_while_a_background_compile_holds_the_race_off(monkeypatch):
    """The worker starts no unit while ``_busy`` (a background compile): the render after the first image must not
    wait out its 4 s budget for a race that cannot run."""
    monkeypatch.setenv(defer.FIRST_WAIT_ENV, "4")
    log: list = []
    defer.schedule(
        0, _units(2, 0.05, log), None, before = lambda: True, after = lambda: None, owner = "a"
    )
    assert defer.eager(0, "a")
    defer.render_begin()
    defer.render_end(busy = lambda: True)
    t = time.perf_counter()
    defer.render_begin()
    assert time.perf_counter() - t < 0.5 and log == []
    defer.render_end(busy = lambda: False)


def test_graphs_re_record_only_after_the_eager_finalizer_applied_its_vetoes(monkeypatch):
    """The finalizer applies stored whole-step vetoes: a render between the last shape and the finalizer must not
    re-record CUDA graphs on a tile the finalizer is about to remove."""
    monkeypatch.setenv(defer.FIRST_WAIT_ENV, "0")
    gate, entered = threading.Event(), threading.Event()

    def after():
        entered.set()
        gate.wait(5)

    defer.schedule(0, [lambda: 1], None, before = lambda: True, after = after, owner = "a")
    assert defer.eager(0, "a")
    defer.render_begin()
    defer.render_end()
    assert entered.wait(5)
    with defer._COND:  # a render arriving before the finalizer ran gets no refresh
        assert defer._STATE["refresh"] is False and defer._STATE["staged"] is True
    gate.set()
    _wait_idle()
    deadline = time.perf_counter() + 5
    while defer.status()["state"] != "done" and time.perf_counter() < deadline:
        time.sleep(0.02)
    assert defer.render_begin() is True
    defer.render_end()


def test_the_idle_race_switch_also_turns_quick_timings_off(monkeypatch):
    assert cut.quick_race_enabled()
    monkeypatch.setenv(defer.RACE_IDLE_ENV, "0")
    assert not cut.quick_race_enabled()
    with cut.quick_scope():
        assert not cut.quick_on()


def test_idle_only_per_render_zero_keeps_the_job_off_the_eager_schedule(monkeypatch):
    monkeypatch.setenv(defer.PER_RENDER_ENV, "0")
    defer.schedule(0, _units(1, 0.01, []), None, before = lambda: True, after = lambda: None, owner = "a")
    assert not defer.eager(0, "a")


def _kernel_client(
    renders,
    triton_s,
    cutlass_s,
    kinds = None,
    gap_s = 0.01,
):
    """A back-to-back client whose renders take ``triton_s`` until a refresh re-records them on the race's winners,
    ``cutlass_s`` after, and ``triton_s`` again after a later refresh (the render check sent them back).
    Returns [(refresh, kernel the render ran)]."""
    out, on_cutlass = [], False
    for i in range(renders):
        refresh = defer.render_begin(key = (kinds[i % len(kinds)] if kinds else "1024x1024x4"))
        if refresh:
            on_cutlass = not on_cutlass
        time.sleep(cutlass_s if on_cutlass else triton_s)
        defer.render_end()
        out.append((refresh, "cutlass" if on_cutlass else "triton"))
        time.sleep(gap_s)
    return out


def _eager_race(monkeypatch, verdicts):
    monkeypatch.setenv(defer.FIRST_WAIT_ENV, "4")
    log: list = []
    defer.schedule(
        0, _units(2, 0.02, log), None, before = lambda: True, after = lambda: None, owner = "a"
    )
    assert defer.eager(0, "a")
    assert defer.verify(
        lambda keep, t_s, c_s: verdicts.append((keep, t_s, c_s))
        or (None if keep else defer.request_refresh())
    )
    return log


def test_winners_slower_inside_the_render_go_back_to_triton(monkeypatch):
    """RTX 4090, FLUX.2 klein 4B INT8: 0.615 s per image on Triton, 0.77-0.83 s once the race's winners were
    recorded. The winners are released only after two Triton renders, timed over two renders, and sent back."""
    verdicts: list = []
    _eager_race(monkeypatch, verdicts)
    got = _kernel_client(10, 0.06, 0.09)
    kernels = [k for _, k in got]
    # render 1 (cold), renders 2-3 timed on Triton, render 4 re-records, renders 5-6 timed on the winners
    assert kernels[:4] == ["triton", "triton", "triton", "cutlass"], got
    assert len(verdicts) == 1 and verdicts[0][0] is False, verdicts
    assert 0.05 < verdicts[0][1] < 0.08 and verdicts[0][2] > verdicts[0][1] * 1.2
    assert kernels[-3:] == ["triton"] * 3, got  # re-recorded back on Triton


def test_winners_faster_inside_the_render_are_kept(monkeypatch):
    verdicts: list = []
    _eager_race(monkeypatch, verdicts)
    got = _kernel_client(10, 0.09, 0.06)
    assert len(verdicts) == 1 and verdicts[0][0] is True, verdicts
    assert [k for _, k in got][-5:] == ["cutlass"] * 5 and [r for r, _ in got].count(True) == 1


def test_renders_of_another_kind_do_not_hold_the_winners_back_for_long(monkeypatch):
    """Every render a different size: no two Triton renders of one kind, so the winners go out after
    ``_CHECK_HOLD_MAX`` renders, unchecked, as before the render check."""
    verdicts: list = []
    _eager_race(monkeypatch, verdicts)
    got = _kernel_client(10, 0.03, 0.03, kinds = list(range(10)))
    first = next(i for i, (r, _) in enumerate(got) if r)
    assert first <= 2 + defer._CHECK_HOLD_MAX, got
    assert verdicts == []


def test_a_render_without_a_kind_is_not_timed_and_the_switch_stops_the_check(monkeypatch):
    monkeypatch.setenv(defer.RENDER_CHECK_ENV, "0")
    assert not defer.verify(lambda *a: None)
    monkeypatch.delenv(defer.RENDER_CHECK_ENV)
    verdicts: list = []
    _eager_race(monkeypatch, verdicts)
    out = []
    for _ in range(8):
        out.append(defer.render_begin())  # no kind: e.g. a render without CUDA graphs
        time.sleep(0.02)
        defer.render_end()
        time.sleep(0.01)
    assert verdicts == [] and out.count(True) == 1
    assert out.index(True) <= 2 + defer._CHECK_HOLD_MAX


def test_the_render_verdict_sends_every_cutlass_entry_back(monkeypatch):
    refreshed = []
    monkeypatch.setattr(defer, "request_refresh", lambda: refreshed.append(True))
    monkeypatch.setattr(g8, "_step_store", lambda *a: None)
    for d in _cut_dicts():
        d.pop(5, None)
    try:
        g8._CUT_PLAN[5] = {("k1",): {512: 3, 4608: 7}, ("k2",): {512: None, 4608: 2}}
        g8._render_verdict(5, None, True, 0.6, 0.55)
        # kept: the graphs record once more on them (A100, FLUX.2 klein 4B: graphs recorded at the render that switched
        # ran 0.550 s per render, re-recorded after the check 0.535 s, as main's)
        assert refreshed == [True] and g8._CUT_PLAN[5][("k1",)][4608] == 7
        g8._render_verdict(5, None, False, 0.615, 0.8)
        assert refreshed == [True, True] and g8._CUT_PLAN.get(5, {}) == {}
    finally:
        for d in _cut_dicts():
            d.pop(5, None)


def _checked_race(monkeypatch):
    verdicts: list = []
    monkeypatch.setenv(defer.FIRST_WAIT_ENV, "4")
    log: list = []
    defer.schedule(
        0, _units(2, 0.02, log), None, before = lambda: True, after = lambda: None, owner = "a"
    )
    assert defer.eager(0, "a")
    assert defer.verify(lambda keep, t_s, c_s: verdicts.append((keep, t_s, c_s)))
    return verdicts


def test_one_slow_triton_render_does_not_keep_slower_winners(monkeypatch):
    """RTX 4090, FLUX.2 klein 4B INT8: winners that ran 0.71-0.77 s per image against 0.61 s on Triton stayed. With
    two samples per side the upper median is the slower one: one render slowed by something the GEMM does not
    change (the background compile finishing, a stalled host) made the Triton side look slower. The faster render of
    each side decides."""
    verdicts = _checked_race(monkeypatch)
    on_cutlass = False
    for r in range(10):
        refresh = defer.render_begin(key = "1024x1024x4")
        if refresh:
            on_cutlass = not on_cutlass
        time.sleep((0.09 if on_cutlass else 0.06) + (0.4 if r == 1 else 0.0))
        defer.render_end()
        time.sleep(0.01)
    assert len(verdicts) == 1 and verdicts[0][0] is False, verdicts
    assert verdicts[0][1] < 0.1, verdicts


def test_a_render_that_starts_while_the_background_compile_runs_is_not_timed(monkeypatch):
    """The render that waits for (or pauses) a background compile runs it inside its own wall time: it starts with
    the compile running and ends with it done. Such a render is no sample of either kernel."""
    _checked_race(monkeypatch)
    compiling = [True]
    busy = lambda: compiling[0]  # noqa: E731
    defer.render_begin(key = "k")
    defer.render_end(busy = busy)  # the load's first render, never timed
    time.sleep(0.01)
    defer.render_begin(key = "k")
    time.sleep(0.2)
    compiling[0] = False  # the compile ends inside this render
    defer.render_end(busy = busy)
    assert defer._CHECK["t"] == {}, defer._CHECK["t"]
    defer.render_begin(key = "k")
    time.sleep(0.02)
    defer.render_end(busy = busy)
    assert [len(v) for v in defer._CHECK["t"].values()] == [1]


def test_triton_samples_from_before_a_background_compile_are_dropped(monkeypatch):
    """Renders 2-6 ran ~0.60 s and 0.55 s from render 7 on an A100 in every arm, whatever the kernel: what a render
    runs changes when a background compile lands. Triton samples from before it are not compared with renders after."""
    _checked_race(monkeypatch)
    compiling = [False]
    busy = lambda: compiling[0]  # noqa: E731
    for _ in range(2):
        defer.render_begin(key = "k")
        time.sleep(0.02)
        defer.render_end(busy = busy)
        time.sleep(0.01)
    assert [len(v) for v in defer._CHECK["t"].values()] == [1]
    compiling[0] = True
    defer.render_begin(key = "k")
    time.sleep(0.02)
    defer.render_end(busy = busy)
    assert defer._CHECK["t"] == {}


def test_a_cancelled_render_is_no_sample(monkeypatch):
    """A stopped or failed render still ends (``finally``): its short wall time must not make faster winners lose."""
    verdicts = _checked_race(monkeypatch)
    on_cutlass = False
    for r in range(10):
        refresh = defer.render_begin(key = "1024x1024x4")
        if refresh:
            on_cutlass = not on_cutlass
        aborted = r == 2 and not on_cutlass
        time.sleep(0.005 if aborted else (0.06 if on_cutlass else 0.09))
        defer.render_end(timed = not aborted)
        time.sleep(0.01)
    assert len(verdicts) == 1 and verdicts[0][0] is True, verdicts
    assert verdicts[0][1] > 0.08, verdicts


def test_winners_that_tie_inside_the_render_are_kept(monkeypatch):
    """A tie (or a Triton side that a fresh graph capture already ran on the winners) keeps them, as main does: only
    clearly slower winners go back."""
    verdicts: list = []
    _eager_race(monkeypatch, verdicts)
    _kernel_client(10, 0.06, 0.06)
    assert len(verdicts) == 1 and verdicts[0][0] is True, verdicts


def test_a_layer_split_render_verdict_reaches_every_card(monkeypatch):
    """A layer split arms one check per card; one render runs on all of them, so each card gets its verdict."""
    monkeypatch.setenv(defer.FIRST_WAIT_ENV, "4")
    got: dict = {0: [], 1: []}
    for card in (0, 1):
        defer.schedule(
            card,
            _units(2, 0.02, []),
            None,
            before = lambda: True,
            after = lambda: None,
            owner = "a",
        )
        assert defer.eager(card, "a")
        assert defer.verify(lambda keep, t_s, c_s, card = card: got[card].append(keep))
    _kernel_client(10, 0.06, 0.09)
    assert got == {0: [False], 1: [False]}, got


def test_renders_that_encoded_prompts_are_compared_only_with_each_other(monkeypatch):
    """Prompt-cache hits on the Triton side and misses (the text encoder runs inside the render) on the winners must
    not make faster winners lose: each side is compared per encode count."""
    verdicts = _checked_race(monkeypatch)
    on_cutlass, on_winners = False, 0
    for r in range(14):
        refresh = defer.render_begin(key = "1024x1024x4")
        if refresh:
            on_cutlass = not on_cutlass
        on_winners += on_cutlass
        miss = (
            on_cutlass and on_winners <= 3
        )  # the first renders on the winners all encode new prompts
        time.sleep((0.06 if on_cutlass else 0.09) + (0.1 if miss else 0.0))
        defer.render_end(variant = 1 if miss else 0)
        time.sleep(0.01)
    assert verdicts and all(v[0] is True for v in verdicts), verdicts


def test_renders_on_other_denoiser_shapes_get_another_variant():
    """FLUX.3 text windows follow the prompt length: renders whose denoiser ran other input shapes are compared only
    with each other; a nested pass (hires) records into the outer render."""
    from core.inference import diffusion_cuda_graph as cg

    def render(*keys, nested = ()):
        began = cg.seen_keys_begin()
        for k in keys:
            cg._SEEN_KEYS[0].add(k)
        if nested:
            inner = cg.seen_keys_begin()
            for k in nested:
                cg._SEEN_KEYS[0].add(k)
            cg.seen_keys_end(inner)
        return cg.seen_keys_end(began)

    short, long_ = render(("txt", 128)), render(("txt", 512))
    assert short is not None and short != long_ and render(("txt", 128)) == short
    assert render(("txt", 128), nested = [("txt", 512)]) == render(("txt", 128), ("txt", 512))
    assert cg._SEEN_KEYS[0] is None
