# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import types

import pytest

from core.inference import diffusion_int8_cutlass as cut
from core.inference import diffusion_int8_cutlass_defer as defer
from core.inference import diffusion_int8_gemm as g8

torch = pytest.importorskip("torch")

HUGE_IDLE_ENV = "UNSLOTH_DIFFUSION_INT8_CUTLASS_HUGE_IDLE"


@pytest.fixture(autouse = True)
def _clean(monkeypatch):
    monkeypatch.delenv(HUGE_IDLE_ENV, raising = False)
    monkeypatch.delenv(defer.DEFER_ENV, raising = False)
    saved = [
        (d, dict(d)) for k, d in vars(g8).items() if k.startswith("_CUT_") and isinstance(d, dict)
    ]
    defer._reset_for_tests()
    yield
    defer._reset_for_tests()
    getattr(defer, "_AFTER_RENDER", []).clear()
    for d, old in saved:
        d.clear()
        d.update(old)


def _key(n = 3072, k = 3072):
    return g8._cut_key(n, k, torch.float32, torch.bfloat16, False)


def _scheduled(monkeypatch):
    calls: list = []

    def schedule(
        index,
        units,
        logger,
        before,
        after,
        owner = None,
        drain = True,
        promote_after = 0,
        pace_after = 0,
    ):
        calls.append({"units": units, "drain": drain, "owner": owner, "pace_after": pace_after})

    monkeypatch.setattr(defer, "schedule", schedule)
    return calls


def _want(huge_key, row_key):
    g8._CUT_LIVE_LATER[0] = {
        "want": [(huge_key, cut._RACE_M_HUGE), (row_key, 2112)],
        "hooked": True,
        "owner": 7,
        "logger": None,
        "inherit": [],
    }


def test_huge_races_are_idle_only_and_row_buckets_keep_the_render_quota(monkeypatch):
    calls = _scheduled(monkeypatch)
    huge_key, row_key = _key(), _key(12288, 3072)
    _want(huge_key, row_key)
    g8._live_units(0)
    drain = [c for c in calls if c["drain"]]
    idle = [c for c in calls if not c["drain"]]
    assert [u.args[1:] for c in drain for u in c["units"]] == [(row_key, 2112)]
    assert [u.args[1:] for c in idle for u in c["units"]] == [(huge_key, cut._RACE_M_HUGE)]
    assert all(c["owner"] == 7 for c in calls)


def test_the_kill_switch_keeps_huge_races_on_the_render_quota(monkeypatch):
    monkeypatch.setenv(HUGE_IDLE_ENV, "0")
    calls = _scheduled(monkeypatch)
    _want(_key(), _key(12288, 3072))
    g8._live_units(0)
    assert len(calls) == 1 and calls[0]["drain"] is True
    assert len(calls[0]["units"]) == 2


class _T:
    def to(self, *a, **k):
        return self

    def __mul__(self, other):
        return self

    __add__ = __rmul__ = __radd__ = __mul__


class _Event:
    def __init__(self, *a, **k):
        pass

    def record(self, *a, **k):
        pass

    def synchronize(self):
        pass

    def elapsed_time(self, other):
        return 1.0


def _card(monkeypatch):
    for name in ("randint", "rand", "randn"):
        monkeypatch.setattr(torch, name, lambda *a, **k: _T())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "Event", _Event)
    monkeypatch.setattr(g8, "_huge_race_fits", lambda *a, **k: True)
    monkeypatch.setattr(g8, "_cut_cache_read", lambda: {})
    monkeypatch.setattr(g8, "_cut_cache_write", lambda table: None)
    g8._CUT_FAMILY[0] = 89
    key = _key()
    g8._CUT_HUGE_UNSEEN[0] = {key: {cut._RACE_M_HUGE: None}}
    return key


def _race_meeting_a_render(calls):
    def race(
        index,
        w,
        ws,
        bias,
        xs_dtype,
        today,
        m,
        epilogue = 0,
    ):
        def fn():
            calls.append(1)
            if len(calls) == 2:
                with defer._COND:
                    defer._STATE["active"] = 1

        cut.time_us({"today": fn, "0": fn}, rounds = 3, reps = 1, warm = 0)
        cut.time_sustained_us({"today": fn, "0": fn}, settle_s = 0.0, measure_s = 0.0)
        return {"tile": None, "us": {"today": 1.0, "0": 1.1}, "m": m}

    return race


def test_an_idle_huge_race_gives_way_to_a_render_and_is_retried(monkeypatch):
    key = _card(monkeypatch)
    calls: list = []
    monkeypatch.setattr(cut, "race", _race_meeting_a_render(calls))
    got = g8._huge_unit_run(0, key, 3072, 3072)
    assert got is False
    assert len(calls) <= 3
    assert key in g8._CUT_HUGE_UNSEEN[0]
    assert (key, cut._RACE_M_HUGE) not in (g8._CUT_LIVE.get(0) or set())
    assert key not in (g8._CUT_RACES.get(0) or {}).get(repr(key), {})


def test_a_quota_huge_race_runs_to_the_end(monkeypatch):
    key = _card(monkeypatch)
    calls: list = []
    monkeypatch.setattr(cut, "race", _race_meeting_a_render(calls))
    with defer._COND:
        defer._STATE["trickle"] = True
    assert g8._huge_unit_run(0, key, 3072, 3072) == 0
    assert key not in (g8._CUT_HUGE_UNSEEN.get(0) or {})


def test_the_kill_switch_never_stops_a_huge_race(monkeypatch):
    monkeypatch.setenv(HUGE_IDLE_ENV, "0")
    key = _card(monkeypatch)
    calls: list = []
    monkeypatch.setattr(cut, "race", _race_meeting_a_render(calls))
    assert g8._huge_unit_run(0, key, 3072, 3072) == 0


def test_a_sustained_measure_stops_part_way(monkeypatch):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "Event", _Event)
    clock = [0.0]

    def perf_counter():
        clock[0] += 0.001
        return clock[0]

    monkeypatch.setattr("time.perf_counter", perf_counter)
    calls: list = []

    def fn():
        calls.append(1)

    stop_after = 40
    with pytest.raises(cut.RaceYield):
        with cut.race_stop(lambda: len(calls) >= stop_after):
            cut.time_sustained_us({"a": fn}, settle_s = 0.01, measure_s = 1.0)
    assert stop_after <= len(calls) < stop_after + 200


def test_load_time_races_never_check_a_stop(monkeypatch):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "Event", _Event)
    out = cut.time_us({"a": lambda: None}, rounds = 2, reps = 1, warm = 1)
    assert set(out) == {"a"}


def test_idle_unit_yield_predicate():
    with defer._COND:
        defer._STATE.update(active = 0, trickle = False, job = None)
    assert not defer.idle_unit_should_yield()
    with defer._COND:
        defer._STATE["active"] = 1
    assert defer.idle_unit_should_yield()
    with defer._COND:
        defer._STATE["trickle"] = True
    assert not defer.idle_unit_should_yield()
    with defer._COND:
        defer._STATE.update(trickle = False, active = 0, job = types.SimpleNamespace(cancelled = True))
    assert defer.idle_unit_should_yield()
    with defer._COND:
        defer._STATE["job"] = None
