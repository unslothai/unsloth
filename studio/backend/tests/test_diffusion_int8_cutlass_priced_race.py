# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import contextlib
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
        defer.DEFER_ENV,
        defer.MAX_RENDERS_ENV,
        defer.PER_RENDER_ENV,
        defer.RACE_IDLE_ENV,
        defer.FIRST_WAIT_ENV,
        defer.PRICE_ENV,
        cut.QUICK_RACE_ENV,
        "UNSLOTH_DIFFUSION_INT8_CUTLASS_RENDER_CHECK",
    ):
        monkeypatch.delenv(env, raising = False)
    monkeypatch.setenv(defer.IDLE_ENV, "600")  # no idle spell unless a test asks for one
    monkeypatch.setenv(defer.FIRST_WAIT_ENV, "0.4")  # the default 4 s, scaled as the timings below
    cut._CLOCK_STABLE.clear()
    defer._reset_for_tests()
    yield
    defer._reset_for_tests()
    cut._CLOCK_STABLE.clear()


def _race_env(monkeypatch, short: dict):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda i = None: (8, 6))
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
        return {n: short[n] for n in fns}

    monkeypatch.setattr(cut, "time_sustained_us", fake_sustained)
    return calls


def _race(m):
    w = torch.zeros(64, 64, dtype = torch.int8)
    ws = torch.ones(64, dtype = torch.bfloat16)
    return cut.race(0, w, ws, None, torch.bfloat16, lambda *a: None, m)


THIN = {"today": 100.0, 0: 95.0, 1: 97.0}  # a 5% short win: under _QUICK_WIN, timed sustained
WIDE = {"today": 100.0, 0: 81.0, 1: 84.0}


def test_a_thin_win_asks_its_price_before_the_sustained_timings(monkeypatch):
    calls = _race_env(monkeypatch, THIN)
    asked = []
    with cut.quick_scope(), cut.race_price(lambda s, w: asked.append((s, w)) or False):
        with pytest.raises(cut.RaceYield):
            _race(max(cut._RACE_M))
    assert calls == []
    ((seconds, win),) = asked
    assert seconds == pytest.approx(2 * cut._SUSTAIN_S * 3) and win == pytest.approx(0.05)
    with cut.quick_scope(), cut.race_price(lambda s, w: True):
        r = _race(max(cut._RACE_M))
    assert calls == [["0", "1", "today"]] and "quick" not in r


def test_a_paired_point_prices_both_sustained_passes(monkeypatch):
    _race_env(monkeypatch, THIN)
    monkeypatch.setattr(cut, "paired_for", lambda m, index = None: True)
    asked = []
    with cut.quick_scope(), cut.race_price(lambda s, w: asked.append(s) or False):
        with pytest.raises(cut.RaceYield):
            _race(max(cut._RACE_M))
    assert asked == [pytest.approx(2 * 2 * cut._SUSTAIN_S * 3)]


def test_wide_wins_load_time_races_and_huge_points_never_ask(monkeypatch):
    asked = []
    price = cut.race_price(lambda s, w: asked.append(s) or False)
    _race_env(monkeypatch, WIDE)
    with cut.quick_scope(), price:
        assert _race(max(cut._RACE_M))["quick"] is True
    _race_env(monkeypatch, THIN)
    with price:  # A load-time race has no quick scope.
        _race(max(cut._RACE_M))
    with cut.quick_scope(), price:
        _race(min(cut._RACE_M))  # never sustained below 1024 rows
    _race_env(monkeypatch, THIN)
    with cut.quick_scope(), price:
        _race(cut._RACE_M_HUGE)  # paced as a 16384-row unit, never priced
    assert asked == []


def _units(n, short_s, sust_s, win, log):
    def unit(i):
        def run():
            stop = defer.unit_stop()
            price = stop.price if stop is not None else None
            try:
                with cut.race_stop(stop), cut.race_price(price):
                    t0 = time.perf_counter()
                    while time.perf_counter() - t0 < short_s:
                        time.sleep(0.005)
                        cut._race_check()
                    cut._price_check(sust_s, win)
                    t0 = time.perf_counter()
                    while time.perf_counter() - t0 < sust_s:
                        time.sleep(0.01)
                        cut._race_check()
            except cut.RaceYield:
                return False
            log.append(i)
            return 1

        return run

    return [unit(i) for i in range(n)]


def _client(renders, render_s, gap_s):
    out = []
    for _ in range(renders):
        t = time.perf_counter()
        refresh = defer.render_begin()
        out.append((time.perf_counter() - t, refresh))
        time.sleep(render_s)
        defer.render_end()
        time.sleep(gap_s)
    return out


# FLUX.2 klein timings on an RTX 3090 scaled by 1/10, with a 5% short win.
RENDER, GAP, SHORT, SUST, WIN = 0.155, 0.014, 0.03, 0.22, 0.05


def _schedule(
    n,
    log,
    short = SHORT,
    sust = SUST,
    win = WIN,
):
    defer.schedule(
        0,
        _units(n, short, sust, win, log),
        None,
        before = lambda: True,
        after = lambda: None,
        owner = "a",
    )
    assert defer.eager(0, "a")


def test_no_render_waits_for_sustained_timings_the_renders_have_not_paid_for():
    log: list = []
    _schedule(3, log)
    got = _client(13, RENDER, GAP)
    waits = [w for w, _ in got]
    assert waits[1] < 3 * SHORT + 0.1, waits
    assert max(waits[2:]) < 0.05, waits
    assert log == []  # 13 renders at a 5% win do not yet pay for one 0.22 s point.
    st = defer.status()
    assert st["priced"] >= 3 and st["state"] in ("pending", "running")


def test_the_race_still_ends_and_its_waits_stay_within_what_the_renders_paid():
    log: list = []
    _schedule(2, log, sust = 0.12)
    got = _client(90, RENDER, GAP)
    waits = [w for w, _ in got]
    assert sorted(log) == [0, 1], (log, sum(waits))
    done = next(i for i, (_, r) in enumerate(got) if r)
    assert 25 <= done <= 85, (done, waits)
    credit = WIN * RENDER * done
    assert sum(waits[2:]) <= credit + 0.12 + 0.1, (sum(waits[2:]), credit)
    assert max(waits[2:]) < 0.12 + 3 * SHORT + 0.1, waits


def test_idle_spells_run_priced_points_without_any_wait(monkeypatch):
    monkeypatch.setenv(defer.IDLE_ENV, "0.05")
    log: list = []
    _schedule(2, log, sust = 0.12)
    got = _client(6, 0.05, 0.6)  # idle gaps longer than a point
    assert sorted(log) == [0, 1]
    assert max(w for w, _ in got) < 0.05 + 2 * SHORT, got


def test_a_render_that_must_wait_stops_a_priced_point_an_idle_spell_started(monkeypatch):
    monkeypatch.setenv(defer.IDLE_ENV, "0.05")
    log: list = []
    _schedule(1, log, sust = 1.0)
    _client(1, 0.02, 0.0)
    time.sleep(0.25)
    t = time.perf_counter()
    defer.render_begin()
    assert time.perf_counter() - t < 0.1 and log == []
    defer.render_end()


def test_the_switch_restores_paced_waits_for_sustained_points(monkeypatch):
    monkeypatch.setenv(defer.PRICE_ENV, "0")
    log: list = []
    _schedule(3, log)
    got = _client(13, RENDER, GAP)
    waits = [w for w, _ in got]
    assert sorted(log) == [0, 1, 2]
    assert max(waits[2:]) > SUST * 0.8, waits
    assert defer.status()["priced"] == 0


def test_wide_win_units_keep_their_schedule():
    log: list = []
    defer.schedule(
        0,
        _units(3, 0.05, 0.0, 0.2, log),
        None,
        before = lambda: True,
        after = lambda: None,
        owner = "a",
    )
    assert defer.eager(0, "a")
    got = _client(5, 0.05, 0.01)
    assert sorted(log) == [0, 1, 2] and got[1][0] < 0.4
    assert defer.status()["priced"] == 0


def test_the_deferred_unit_gives_way_at_its_price_and_keeps_nothing_of_the_point(monkeypatch):
    @contextlib.contextmanager
    def hold(index):
        yield True

    import core.inference.diffusion_cuda_graph as cg

    monkeypatch.setattr(cg, "hold_device_off_capture", hold)
    monkeypatch.setattr(torch.cuda, "device", lambda d: contextlib.nullcontext())
    raced = []

    def fake_plan(*a, **k):
        try:
            cut._price_check(2.0, 0.03)
        except cut.RaceYield:
            return {}
        raced.append(1)
        return {"k": {}}

    monkeypatch.setattr(g8, "_cutlass_plan", fake_plan)
    results = []
    unit = lambda: results.append(g8._defer_unit(0, None, ("v2",), "k", None)) or results[-1]  # noqa: E731
    defer.schedule(0, [unit], None, before = lambda: True, after = lambda: None, owner = "a")
    assert defer.eager(0, "a")
    defer.render_begin()
    defer.render_end()
    deadline = time.perf_counter() + 2
    while not results and time.perf_counter() < deadline:
        time.sleep(0.01)
    with defer._COND:
        while defer._STATE["running"]:
            defer._COND.wait(0.02)
    assert results == [False] and raced == []
    st = defer.status()
    assert st["priced"] == 1 and st["yields"] == 0 and st["pending_units"] == 1
    t = time.perf_counter()
    defer.render_begin()
    assert time.perf_counter() - t < 0.05
    defer.render_end()


def test_priced_points_never_skip_to_the_first_wait_once_paid():
    log: list = []
    _schedule(4, log, short = 0.01, sust = 0.05, win = 0.08)
    first = _client(1, RENDER, 0.2)  # the gap lets every shape reach its price
    assert defer.status()["priced"] >= 4 and log == []
    got = first + _client(24, RENDER, GAP)
    waits = [w for w, _ in got]
    assert max(waits[1:]) < 0.05 + 0.01 + 0.06, waits
    credit = 0.08 * RENDER * len(got)
    assert sum(waits[1:]) <= credit + 0.05 + 0.06, (sum(waits[1:]), credit)


def test_a_paid_point_is_charged_before_the_next_priced_point_starts():
    starts: list = []
    log: list = []
    units = _units(4, 0.02, 0.15, 0.08, log)

    def counted(i, fn):
        def run():
            starts.append(i)
            return fn()

        return run

    defer.schedule(
        0,
        [counted(i, u) for i, u in enumerate(units)],
        None,
        before = lambda: True,
        after = lambda: None,
        owner = "a",
    )
    assert defer.eager(0, "a")
    for _ in range(40):
        _client(1, RENDER, 0.01)
        if len(log) >= 2:
            break
    assert len(log) >= 2
    assert len(starts) == 4 + len(log), starts


def test_no_idle_unit_runs_while_a_render_finishes_its_first_wait(monkeypatch):
    monkeypatch.setenv(defer.IDLE_ENV, "0.10")
    starts: list = []
    log: list = []
    units = _units(3, 0.06, 0.22, 0.05, log)

    def counted(i, fn):
        def run():
            starts.append(i)
            return fn()

        return run

    defer.schedule(
        0,
        [counted(i, u) for i, u in enumerate(units)],
        None,
        before = lambda: True,
        after = lambda: None,
        owner = "a",
    )
    assert defer.eager(0, "a")
    _client(1, 0.04, 0.01)
    defer.render_begin()
    assert starts == [0, 1, 2] and defer.status()["yields"] == 0, starts
    defer.render_end()
