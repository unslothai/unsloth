# SPDX-License-Identifier: AGPL-3.0-only
"""Observed times between polls and a package reading just after a gap."""

import pytest

from test_energy_host import OWNER, setup
from test_energy_math import J, T, new_book, point, request, tick, today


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
