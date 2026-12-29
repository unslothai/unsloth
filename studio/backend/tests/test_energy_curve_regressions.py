# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""Request cuts must not change sensor coverage or the host's energy bill."""

from copy import deepcopy

import pytest

from test_energy_math import J, PLAN, T, UTC, new_book, point, request, tick, today
from utils.energy_math import _Curve, _supplement, erase, record


@pytest.mark.parametrize("starts", [(), (6500,), (10000,), (10, 6200, 9000, 12000)])
@pytest.mark.parametrize("mode", ["gpu", "both"])
def test_stale_endpoint_before_valid_ring_preserves_energy_for_any_requests(starts, mode):
    book = new_book()
    before = point(0, gpu = 50, gpuStamp = T - 9000)
    trace = [(T + t, 50) for t in range(6500, 14501, 100)]
    after = point(14500, gpu = 50, gpuTrace = trace)
    events = [request(start, 14500, name = str(start)) for start in starts]
    tick(book, before, after, events, dict(PLAN, mode = mode))
    day = book["days"]["2026-01-02"]
    total = today(book)
    assert total["gpu"] * J == pytest.approx(400)
    assert total["missing"] == pytest.approx(6.5)
    assert total["cost"] * J == pytest.approx((400 if mode == "gpu" else 1200) * 10)
    assert day["quality"]["gpu"] == dict(measured = 8, missing = 6.5, interpolated = 0)
    assert len(day["gaps"]) == 1
    assert day["gaps"][0]["end"] == T + 6500


@pytest.mark.parametrize("events", [[], [request(12000, 14000)]])
def test_cpu_ring_records_the_measured_suffix_after_an_overlong_pair(events):
    book = new_book()
    before = point(0, stamp = -7000)
    trace = [(T + ms, 100) for ms in (9000, 11000, 13000, 14500)]
    tick(book, before, point(14500, cpuTrace = trace), events, dict(PLAN, mode = "cpu"))
    assert today(book)["cpu"] * J == pytest.approx(550)
    assert today(book)["missing"] == 9
    assert not today(book).get("estimated")


@pytest.mark.parametrize("missing", [None, 50])
def test_late_diagnostic_counts_only_the_valid_part_of_a_recovered_ring(missing):
    book = new_book()
    plan = dict(PLAN, mode = "cpu")
    tick(book, point(0, gpu = None), point(14500, gpu = None), plan = plan)
    # Replay a delayed non-billed sensor, once with an explicit outage and
    # once with an excessively old anchor. The CPU bill is already settled.
    curve = _Curve([(T - 9000, missing), (T + 6500, 50), (T + 14500, 50)])
    _supplement(book, "gpu", curve, T, T + 14500, [(T + 14500, 1, False)], UTC)
    assert today(book)["gpu"] * J == pytest.approx(400)
    assert today(book)["kwh"] * J == pytest.approx(1450)
    assert today(book)["seconds"] == 14.5


@pytest.mark.parametrize("sensor, period, step", [("gpu", 3000, 100), ("cpu", 6000, 2000)])
def test_fallback_persists_until_history_is_restored(sensor, period, step):
    book = new_book()
    plan = dict(PLAN, mode = sensor)
    key = sensor + "Trace"
    watts = point(0)[sensor]
    previous = point(0, **{key: [(T - step, watts), (T, watts)]})
    for at in range(period, 60001, period):
        current = point(at, **{key: []})
        tick(book, previous, current, [request(at - 1500, at - 500, name = str(at))], plan)
        assert book["generation"].get("estimated")
        previous = current
    recovered = [(T + t, watts) for t in range(60000, 60000 + period + 1, step)]
    tick(book, previous, point(60000 + period, **{key: recovered}), [request(60000, 61000)], plan)
    assert not book["generation"].get("estimated")
    row = book["days"]["2026-01-02"]
    assert row["quality"][sensor] == dict(measured = period / 1000, interpolated = 60, missing = 0)
    assert len(row["interpolations"]) == 1
    assert row["interpolations"][0]["reason"] == "fallback"
    assert row["sum"]["genEstimated"] == 60000 // period


@pytest.mark.parametrize("sensor, period, step", [("gpu", 3000, 100), ("cpu", 6000, 2000)])
@pytest.mark.parametrize("dt, elapsed", [(16000, 16000), (6000, 3000)])
def test_initial_gap_retains_history_capability(sensor, period, step, dt, elapsed):
    book = new_book()
    plan = dict(PLAN, mode = sensor)
    key = sensor + "Trace"
    watts = point(0)[sensor]
    initial = point(0, **{key: [(T - step, watts), (T, watts)]})
    after_gap = dict(point(dt, **{key: []}), mono = elapsed)
    next_poll = dict(point(dt + period, **{key: []}), mono = elapsed + period)
    tick(book, initial, after_gap, plan = plan)
    tick(book, after_gap, next_poll, [request(dt + 500, dt + 1500)], plan)
    row = book["days"]["2026-01-02"]
    assert row["quality"][sensor] == dict(
        measured = 0, interpolated = period / 1000, missing = elapsed / 1000
    )
    assert today(book)["kwh"] * J == pytest.approx(watts * period / 1000)
    assert today(book)["genEstimated"] == 1


@pytest.mark.parametrize("reset", ["session", "device", "pause"])
def test_previous_ring_does_not_taint_a_new_endpoint_only_source(reset):
    book = new_book()
    plan = dict(PLAN, mode = "gpu")
    initial = point(0, gpuTrace = [(T - 100, 40), (T, 40)])
    tick(book, initial, point(3000), plan = plan, finalize = reset == "pause")
    assert today(book)["estimated"]
    current = point(6000, gpuSet = "new" if reset == "device" else None)
    session = "next" if reset == "session" else "s"
    record(book, plan, point(3000), current, session, [], tz = UTC)
    after = point(9000, gpuSet = current["gpuSet"])
    record(book, plan, current, after, session, [request(6500, 7500)], tz = UTC)
    assert not book["generation"].get("estimated")


@pytest.mark.parametrize("cancel", ["erase", "late"])
def test_midnight_estimate_can_be_revoked_without_tainting_today(cancel):
    book = new_book()
    trace = [(T + i, 40) for i in range(-1500, 1501, 100) if not -1200 < i < -400]
    mid = point(1500, gpuTrace = trace)
    tick(book, point(-1500), mid, [request(-700, 500)], dict(PLAN, mode = "gpu"))
    assert today(book)["genEstimated"] == today(book)["crossing"]["genEstimated"] == 1
    assert not today(book).get("estimated")
    events = [request(2000, 3500, name = "measured")]
    if cancel == "erase":
        erase(book, "2026-01-01", "2026-01-01", tz = UTC)
    else:
        events.append(request(300, 450, name = "late"))
    after = point(4500, gpuTrace = [(T + i, 40) for i in range(1500, 4501, 100)])
    tick(book, mid, after, events, dict(PLAN, mode = "gpu"))
    assert today(book)["pricedTokens"] == 50
    assert not today(book).get("genEstimated")
    assert not today(book).get("estimated")
    assert "crossing" not in today(book)
    assert book["days"]["2026-01-02"]["quality"]["measured"] == 4.5


def test_revoke_only_the_intersecting_estimate_and_retain_idle_interpolation():
    book = new_book()
    trace = [(T, 40), (T + 3000, 40)]
    mid = point(3000, gpuTrace = trace)
    tick(book, point(0), mid, [request(100, 500), request(1900, 2200, name = "b")])
    assert today(book)["genEstimated"] == 2
    tick(book, mid, point(6000), [request(200, 300, name = "c")])
    assert today(book)["genEstimated"] == 1
    tick(book, point(6000), point(9000), [request(2000, 2100, name = "d")])
    assert not today(book).get("genEstimated")
    assert today(book)["estimated"]
    assert today(book)["pricedTokens"] == 0


@pytest.mark.parametrize("late", [False, True])
def test_edit_does_not_mutate_shared_days_even_when_it_revokes_a_quote(late):
    book = new_book()
    tick(book, point(0), point(3000), [request(100, 500)])
    baseline = deepcopy(book["days"])
    shared = book["_sharedDays"] = book["days"].copy()
    events = [request(200, 300, name = "late")] if late else []
    tick(book, point(3000), point(6000), events)
    assert shared == baseline
    assert today(book)["seconds"] == 6
    assert today(book)["pricedTokens"] == (0 if late else 50)
