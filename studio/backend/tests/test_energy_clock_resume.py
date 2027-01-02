# SPDX-License-Identifier: AGPL-3.0-only
"""Observed times between polls and a package reading just after a gap."""

from datetime import timezone

import pytest

from test_energy_host import OWNER, setup
from test_energy_math import J, PLAN, T, new_book, point, request, tick, today
from utils.energy_math import erase


@pytest.mark.parametrize("midnight", [False, True])
@pytest.mark.parametrize("actor", ["x", "owner"])
@pytest.mark.parametrize("correction", [0, -900])
def test_observed_tariff_crossing_and_return(tmp_path, midnight, actor, correction):
    # From 50 to 350 ms after the boundary. The clock moves only after it ends.
    boundary = T if midnight else T + 61 * 60_000
    before, after = (8, 2) if midnight else (2, 8)
    hw, _, service, reopen = setup(tmp_path, boundary - 2500)
    hw.window(actor, 2.55, 2.85, 50)
    rows = [hw.requests[-1]]
    if actor == "owner":
        hw.complete(OWNER, "observed", 2.55, 2.85, 50)
        rows.append(hw.events[OWNER][-1])
    for row in rows:
        row.update(
            started_monotonic = (hw.mono + 2550) / 1000,
            finished_monotonic = (hw.mono + 2850) / 1000,
        )
    hw.step()
    hw.t += correction
    service.tick()
    for reader in (service, reopen()):
        view = reader.view(OWNER)
        total = view["totals"]["All time"]
        assert total["seconds"] == pytest.approx(3)
        assert total["kwh"] * J == pytest.approx(600)
        if actor == "owner":
            assert total["genCost"] * J == pytest.approx(60 * after)
            assert total["genSeconds"] == pytest.approx(0.3)
            assert total["pricedTokens"] == 50
            assert not total.get("genEstimated")
        else:
            assert total["tokens"] == total["pricedTokens"] == 0
        # The reverse step lies somewhere in the last 150 ms. Its position
        # affects the machine's subtotal but not this finished generation.
        rates = [200 * (t * after + (3 - t) * before) for t in (0.35, 0.5)]
        assert min(rates) - 0.001 <= total["cost"] * J <= max(rates) + 0.001
        assert bool(total.get("estimated")) == bool(correction)
        if midnight and correction:
            assert 2.5 <= view["totals"]["Today"]["seconds"] <= 2.65
            assert view["totals"]["Today"]["tokens"] == 0


def test_repeated_tariff_boundary_survives_deferred_settlement():
    from test_energy_host import PLAN

    h = new_book()
    plan = dict(PLAN, extra = 0, efficiency = 100)
    start = 61 * 60_000 - 2500
    a = point(start, start)
    b = dict(point(start + 2100, start), mono = start + 3000)
    c = dict(point(start + 5100, start + 5100), mono = start + 6000)
    q = dict(
        request(start + 1785, start + 1995),
        opened = T + start + 2550,
        completed = T + start + 2850,
    )
    tick(h, a, b, [q], plan)
    assert h["last"] == a["t"]
    tick(h, b, c, [request(start + 2400, start + 2600, 3, "second")], plan)
    assert today(h)["genCost"] * J == pytest.approx(140 * (0.3 * 8 + 0.1 * 2 + 0.1 * 8))
    assert today(h)["pricedTokens"] == 53
    assert today(h)["seconds"] == pytest.approx(6)


def test_reverse_step_before_reply_uses_the_previous_rate(tmp_path):
    boundary = T + 61 * 60_000
    hw, _, service, _ = setup(tmp_path, boundary + 20)
    # The sampled wall clock already passed the boundary, then it steps back
    # before the reply. The true reply lies entirely in the preceding minute.
    hw.t -= 900
    hw.window("owner", 0.1, 0.4, 50)
    hw.complete(OWNER, "observed", 0.1, 0.4, 50)
    for row in (hw.requests[-1], hw.events[OWNER][-1]):
        row.update(
            started_monotonic = (hw.mono + 100) / 1000,
            finished_monotonic = (hw.mono + 400) / 1000,
        )
    hw.step()
    service.tick()
    total = service.view(OWNER)["totals"]["All time"]
    assert total["genCost"] * J == pytest.approx(60 * 2)
    assert total["pricedTokens"] == 50
    assert not total.get("genEstimated")
    assert total["estimated"]


@pytest.mark.parametrize("actor", ["owner", "x"])
@pytest.mark.parametrize("midnight", [False, True])
def test_clock_steps_cancel_between_polls(tmp_path, actor, midnight):
    boundary = T if midnight else T + 61 * 60_000
    before, after = (8, 2) if midnight else (2, 8)
    hw, _, service, reopen = setup(tmp_path, boundary + 20)
    # Both poll clocks advance by exactly 3 s. Only the request witnesses
    # the return to the previous tariff, from 780 to 480 ms before the cut.
    hw.t -= 900
    hw.window(actor, 0.1, 0.4, 50)
    rows = [hw.requests[-1]]
    if actor == "owner":
        hw.complete(OWNER, "observed", 0.1, 0.4, 50)
        rows.append(hw.events[OWNER][-1])
    for row in rows:
        row.update(
            started_monotonic = (hw.mono + 100) / 1000,
            finished_monotonic = (hw.mono + 400) / 1000,
        )
    hw.t += 900
    hw.step()
    service.tick()
    for reader in (service, reopen()):
        view = reader.view(OWNER)
        total = view["totals"]["All time"]
        assert total["seconds"] == pytest.approx(3)
        assert total["kwh"] * J == pytest.approx(600)
        if actor == "owner":
            assert total["genCost"] * J == pytest.approx(60 * before)
            assert total["pricedTokens"] == 50
            assert not total.get("genEstimated")
        else:
            assert total["tokens"] == total["pricedTokens"] == 0
        # The bracket around each step is uncertain, but the reply is not.
        prior_seconds = (total["cost"] * J / 200 - 3 * after) / (before - after)
        assert 0.3 - 1e-6 <= prior_seconds <= 3
        assert total["estimated"]
        if midnight:
            assert view["health"]["dayBefore"]["seconds"] == pytest.approx(prior_seconds)


@pytest.mark.parametrize("restart", [False, True])
@pytest.mark.parametrize("erase_yesterday", [False, True])
def test_erase_uses_observed_dates_for_overlapping_replies(tmp_path, restart, erase_yesterday):
    hw, _, service, reopen = setup(tmp_path, T + 20)
    hw.t -= 900
    for start, end, tokens in [(100, 400, 50), (200, 600, 30)]:
        hw.window("owner", start / 1000, end / 1000, tokens)
        hw.complete(OWNER, str(start), start / 1000, end / 1000, tokens)
        for row in (hw.requests[-1], hw.events[OWNER][-1]):
            row.update(
                started_monotonic = (hw.mono + start) / 1000,
                finished_monotonic = (hw.mono + end) / 1000,
            )
    hw.t += 900
    hw.step()
    service.tick()
    if restart:
        service = reopen()
    group = service.view(OWNER)["totals"]["Generation"]
    assert group["genSeconds"] == pytest.approx(0.5)
    assert group["genCost"] * J == pytest.approx(100 * 8)
    assert group["pricedTokens"] == 80
    day = "2026-01-01" if erase_yesterday else "2026-01-02"
    service.delete(OWNER, day, day, 1)
    for reader in (service, reopen()):
        totals = reader.view(OWNER)["totals"]
        expected = 0 if erase_yesterday else 80
        assert totals["All time"]["tokens"] == totals["All time"]["pricedTokens"] == expected
        assert totals["Generation"]["tokens"] == totals["Generation"]["pricedTokens"] == expected
        assert totals["Generation"]["genCost"] * J == pytest.approx(0 if erase_yesterday else 800)


@pytest.mark.parametrize("reverse", [False, True])
def test_overlapping_group_ending_across_midnight_can_be_erased(tmp_path, reverse):
    hw, _, service, reopen = setup(tmp_path, T - 2500)
    # In the reverse case the second finishes on the previous date after
    # a backward step, before the clock returns to normal.
    for start, end, tokens in [(2400, 2850, 50), (2550, 2950, 30)]:
        hw.window("owner", start / 1000, end / 1000, tokens)
        hw.complete(OWNER, str(start), start / 1000, end / 1000, tokens)
        for row in (hw.requests[-1], hw.events[OWNER][-1]):
            row.update(
                started_monotonic = (hw.mono + start) / 1000,
                finished_monotonic = (hw.mono + end) / 1000,
            )
            if reverse and end == 2950:
                row["finished_at"] -= 0.9
    hw.step()
    service.tick()
    service = reopen()
    totals = service.view(OWNER)["totals"]
    billed = totals["All time"]
    assert billed["tokens"] == 80
    assert billed["kwh"] * J == pytest.approx(600)
    assert totals["Generation"]["seconds"] == pytest.approx(0.55)
    if reverse:
        assert billed["pricedTokens"] == 0
        assert billed["partialTokens"]
        assert totals["Generation"]["cost"] > 0
        assert totals["Generation"]["incomplete"]
    else:
        assert billed["pricedTokens"] == 80
        assert billed["genCost"] * J == pytest.approx(200 * (0.1 * 8 + 0.45 * 2))
    day = "2026-01-02" if reverse else "2026-01-01"
    service.delete(OWNER, day, day, 1)
    totals = reopen().view(OWNER)["totals"]
    assert totals["All time"]["tokens"] == (30 if reverse else 80)
    assert totals["All time"]["pricedTokens"] == totals["Generation"]["tokens"] == 0


@pytest.mark.parametrize("mode", ["both", "gpu"])
@pytest.mark.parametrize("erase_yesterday", [False, True])
def test_erase_filters_delayed_cpu_by_observed_calendar(erase_yesterday, mode):
    h = new_book()
    plan = dict(PLAN, mode = mode)
    a, b, c = point(20, 20), point(3020, 20), point(6020, 6020)
    observed = dict(request(120, 420), opened = T - 780, completed = T - 480)
    tick(h, a, b, [observed], plan)
    # In GPU mode the CPU is a deferred diagnostic only.
    assert h["last"] == (a if mode == "both" else b)["t"]
    day = "2026-01-01" if erase_yesterday else "2026-01-02"
    erase(h, day, day, at = b["t"], tz = timezone.utc)
    tick(h, b, c, plan = plan)
    if erase_yesterday:
        assert day not in h["days"]
        assert 3 < today(h)["seconds"] <= 5.7
        assert h["generation"]["tokens"] == 0
    else:
        assert today(h)["seconds"] == pytest.approx(3)
        prior = h["days"]["2026-01-01"]["sum"]
        assert prior["seconds"] >= 0.3
        assert prior["cpu"] * J == pytest.approx(prior["seconds"] * 100)
        assert prior["tokens"] == prior["pricedTokens"] == 50
        watts = 140 if mode == "both" else 40
        assert prior["genCost"] * J == pytest.approx(0.3 * watts * 10)


def test_completion_at_poll_boundary_is_an_observation(tmp_path):
    hw, _, service, _ = setup(tmp_path, T + 61 * 60_000 - 2500)
    hw.window("owner", 2.6, 3.0, 50)
    hw.complete(OWNER, "observed", 2.6, 3.0, 50)
    for row in (hw.requests[-1], hw.events[OWNER][-1]):
        row.update(
            started_monotonic = (hw.mono + 2600) / 1000,
            finished_monotonic = (hw.mono + 3000) / 1000,
        )
    hw.step()
    hw.t -= 900
    service.tick()
    total = service.view(OWNER)["totals"]["All time"]
    assert total["genCost"] * J == pytest.approx(80 * 8)
    assert total["pricedTokens"] == 50


@pytest.mark.parametrize("poll", [5000, 6000, 7000])
def test_package_restart_keeps_one_anchor_until_next_publication(poll):
    h = new_book()
    samples = []
    for t in [0, 3000, poll, 9000]:
        knots = [(T + ms, 100) for ms in range(-1000, t + 1, 2000) if ms != 3000]
        stamp = 3000 if t == 3000 else knots[-1][0] - T
        samples.append(point(t, stamp, None if t == 3000 else 100, cpuTrace = knots))
    for a, b in zip(samples, samples[1:]):
        events = [request(5100, 5900)] if a["t"] < T + 5900 <= b["t"] else []
        tick(h, a, b, events)
    assert today(h)["cpu"] * J == pytest.approx(500)
    assert today(h)["missing"] == pytest.approx(4)
    assert today(h)["pricedTokens"] == 50
    assert h["generation"]["cpu"] * J == pytest.approx(80)
    assert not h["generation"].get("estimated")


@pytest.mark.parametrize("finalize", [True, False])
def test_lone_unconfirmed_cpu_reading_never_extrapolates(finalize):
    h = new_book()
    a = point(3000, 3000, None)
    b = point(6000, 5000, cpuTrace = [(T + 5000, 100)] if finalize else [])
    tick(h, a, b, [request(5100, 5900)], finalize = finalize)
    assert today(h)["cpu"] == 0
    assert today(h)["missing"] == pytest.approx(3)
    assert today(h)["pricedTokens"] == 0
    assert not h.get("_tail")
