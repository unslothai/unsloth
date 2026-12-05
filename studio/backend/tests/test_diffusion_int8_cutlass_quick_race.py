# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Quick deferred CUTLASS races (CPU, fakes only).

On an L4 a deferred race unit of one FLUX.3 klein weight shape took 5.7 s, 80% of it the sustained timings of its two
large race points, and one ran at the end of each of renders 1-4: renders 2-5 of a back-to-back client waited 2.7-5.6 s.
A deferred image race now takes a wide short-timing win without the sustained timings, and a render's end keeps racing
shapes while the next one should end within ``QUOTA_S_ENV`` seconds, so the second render waits once."""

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
        "UNSLOTH_DIFFUSION_INT8_CUTLASS_DEFER_QUOTA_S",
    ):
        monkeypatch.delenv(env, raising = False)
    monkeypatch.setenv(defer.IDLE_ENV, "600")  # no idle spell: only render ends race
    cut._PAIRED_ROWS.clear()
    cut._CLOCK_STABLE.clear()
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


def _units(n, s, log):
    def unit(i):
        def run():
            time.sleep(s)
            log.append(i)
            return 1

        return run

    return [unit(i) for i in range(n)]


def _wait_done():
    with defer._COND:
        while defer._STATE["running"] or defer._STATE["quota"]:
            defer._COND.wait(0.05)


def test_one_render_end_races_every_quick_shape(monkeypatch):
    """Four 50 ms shapes: the first render's end races all four, the second render waits once, the third never."""
    log: list = []
    defer.schedule(
        0, _units(4, 0.05, log), None, before = lambda: True, after = lambda: None, owner = "a"
    )
    defer.extend_quota(0, "a")
    defer.render_begin()
    defer.render_end()
    t0 = time.perf_counter()
    defer.render_begin()
    waited = time.perf_counter() - t0
    assert log == [0, 1, 2, 3] and waited < 2.0
    defer.render_end()
    _wait_done()
    st = defer.status()
    assert st["state"] == "done" and st["extended"] == 3 and st["trickled"] == 4
    t0 = time.perf_counter()
    defer.render_begin()
    assert time.perf_counter() - t0 < 0.05
    defer.render_end()


@pytest.mark.parametrize(
    "env",
    [
        ("UNSLOTH_DIFFUSION_INT8_CUTLASS_DEFER_QUOTA_S", "0"),
        ("UNSLOTH_DIFFUSION_INT8_CUTLASS_QUICK_RACE", "0"),
    ],
)
def test_the_switches_restore_one_shape_per_render(monkeypatch, env):
    monkeypatch.setenv(*env)
    log: list = []
    defer.schedule(
        0, _units(3, 0.01, log), None, before = lambda: True, after = lambda: None, owner = "a"
    )
    defer.extend_quota(0, "a")
    for want in ([0], [0, 1], [0, 1, 2]):
        defer.render_begin()
        assert log == want[:-1]
        defer.render_end()
        _wait_done()
        assert log == want
    assert defer.status()["extended"] == 0


def test_a_slow_shape_keeps_one_shape_per_render(monkeypatch):
    """A unit past the budget (an sm75 native race, a sustained race) is not followed by another in the same wait."""
    monkeypatch.setenv(defer.QUOTA_S_ENV, "0.3")
    log: list = []
    defer.schedule(
        0, _units(2, 0.35, log), None, before = lambda: True, after = lambda: None, owner = "a"
    )
    defer.extend_quota(0, "a")
    defer.render_begin()
    defer.render_end()
    _wait_done()
    assert log == [0] and defer.status()["extended"] == 0


def test_a_job_that_does_not_opt_in_keeps_one_shape_per_render():
    """The sm75 native race (2.3-3.3 s units on a T4) and the step check schedule without ``extend``."""
    log: list = []
    defer.schedule(
        0, _units(3, 0.01, log), None, before = lambda: True, after = lambda: None, owner = "a"
    )
    defer.render_begin()
    defer.render_end()
    _wait_done()
    assert log == [0] and defer.status()["extended"] == 0


def test_the_deferred_cutlass_race_opts_in(monkeypatch):
    got = {}
    monkeypatch.setattr(defer, "schedule", lambda *a, **k: got.update(owner = k.get("owner")))
    monkeypatch.setattr(
        defer, "extend_quota", lambda index, owner = None: got.update(extend = (index, owner))
    )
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
        g8._CUT_DEFER_KEYS.pop(7, None)
        g8._CUT_LIVE_LATER.pop(7, None)
        g8._CUT_PLAN.pop(7, None)
        g8._CUT_MIX.pop(7, None)
    assert got["extend"] == (7, got["owner"])
