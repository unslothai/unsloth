# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Gaps, tariff changes and erasure in a multi-poll sensor window."""

import pytest

from test_energy_host import OWNER, setup
from test_energy_math import J, T, UTC, new_book, point, request, tick, today
from utils.energy_math import erase


@pytest.mark.parametrize("drift", [-990, -500, 500, 990])
def test_one_tariff_for_host_and_reply_across_post_completion_correction(tmp_path, drift):
    hw, _, service, reopen = setup(tmp_path)
    hw.window("owner", 0.005, 2.990, 50)
    hw.complete(OWNER, 0, 0.005, 2.990, 50)
    for row in (hw.requests[-1], hw.events[OWNER][-1]):
        row.update(
            started_monotonic = (hw.mono + 5) / 1000,
            finished_monotonic = (hw.mono + 2990) / 1000,
        )
    hw.step()
    hw.t += drift
    service.tick()
    for reader in (service, reopen()):
        view = reader.view(OWNER)
        s = view["totals"]["All time"]
        assert not view["error"]
        # The change of price occurred one second into a three-second poll.
        assert s["genSeconds"] == pytest.approx(2.985)
        assert s["genCost"] * J == pytest.approx(200 * (0.995 * 2 + 1.99 * 8))
        assert s["cost"] * J == pytest.approx(200 * (1 * 2 + 2 * 8))
        assert s["genCost"] <= s["cost"]
        assert s["pricedTokens"] == 50


@pytest.mark.parametrize("first_pair", [(0, 2000), (500, 2000)])
def test_resumed_cpu_ring_accounts_for_each_proven_pair(first_pair):
    book = new_book()
    failed = point(3000, cpu = None)
    tick(book, point(0), failed, [request(600, 1500)])
    history = [(T + ms, 100) for ms in (*first_pair, 6000, 8000)]
    tick(
        book,
        failed,
        point(8000, cpuTrace = history),
        [request(6500, 7500, name = "after")],
    )
    s = today(book)
    known = 2 + (first_pair[1] - first_pair[0]) / 1000
    assert s["seconds"] == pytest.approx(known)
    assert s["missing"] == pytest.approx(8 - known)
    assert s["cpu"] * J == pytest.approx(100 * known)
    assert s["kwh"] * J == pytest.approx(140 * known)
    assert s["gpu"] * J == pytest.approx(320)
    assert s["tokens"] == s["pricedTokens"] == 100
    assert not s.get("estimated")
    assert s["genCost"] * J == pytest.approx(140 * 1.9 * 10)


def test_partial_recovery_never_prices_a_query_crossing_a_hole():
    book = new_book()
    failed = point(3000, cpu = None)
    tick(book, point(0), failed)
    history = [(T + ms, 100) for ms in (0, 2000, 6000, 8000)]
    tick(book, failed, point(8000, cpuTrace = history), [request(1500, 7000)])
    s = today(book)
    assert s["tokens"] == 50
    assert s["pricedTokens"] == 0
    assert s["missing"] == pytest.approx(4)
    assert book["days"]["2026-01-02"]["gaps"] == [
        dict(start = T + 2000, end = T + 6000, seconds = 4, reason = "cpu")
    ]


@pytest.mark.parametrize("half_width", [200, 300, 400, 500, 600])
@pytest.mark.parametrize("start", [2900, 3000, 4000])
def test_smi_cannot_hide_a_driver_gap_in_a_delayed_poll(half_width, start):
    h = new_book()
    trace = [(T + i, 20) for i in range(-500, 6001, 100) if abs(i - 3000) >= half_width]
    mid = point(3000, 2000, gpu = 320)
    queries = [request(start, start + 100)]
    first, second = (queries, []) if start < 3000 else ([], queries)
    tick(h, point(0, gpu = 20), mid, first)
    tick(h, mid, point(6000, gpu = 20, gpuTrace = trace), second)
    day = h["days"]["2026-01-02"]
    gap = 2 * half_width / 1000 if half_width > 250 else 0
    assert day["quality"]["gpu"]["interpolated"] == pytest.approx(gap)
    assert day["quality"]["measured"] == pytest.approx(6 - gap)
    assert bool(h["generation"].get("estimated")) == bool(gap and start < 4000)
    assert day["sum"]["pricedTokens"] == 50
    if gap:
        assert len(day["interpolations"]) == 1
        assert day["interpolations"][0]["reason"] == "cadence"
    else:
        assert h["generation"]["gpu"] * J == pytest.approx(2)


def test_erasure_remains_inclusive_with_late_or_reordered_callbacks():
    h = new_book()
    tick(h, point(0), point(1000))
    erase(h, "2026-01-02", "2026-01-02", T + 1000, UTC)
    erase(h, "2026-01-01", "2026-01-01", T + 500, UTC)
    events = [
        request(750, 999, 13, "old"),
        request(750, 1000, 7, "boundary"),
        request(1050, 1900, 11, "new"),
    ]
    tick(h, point(1000), point(3000), events)
    assert today(h)["tokens"] == today(h)["pricedTokens"] == 11
    assert today(h)["seconds"] == pytest.approx(2)


@pytest.mark.parametrize("ring_start", [3000, 3400, 5000])
def test_deferred_smi_estimate_survives_until_nvml_replaces_it(ring_start):
    h = new_book()
    mid = point(3000, 2000, gpu = 320)
    tick(h, point(0, gpu = 20), mid)
    trace = [(T + i, 20) for i in range(-500, 6001, 100) if abs(i - 3000) >= 400]
    later = point(6000, 3100, gpu = 20, gpuTrace = trace)
    tick(h, mid, later, [request(3200, 3300)])
    next_ring = [(T + i, 20) for i in range(ring_start, 9001, 100)]
    tick(h, later, point(9000, gpu = 20, gpuTrace = next_ring))
    quality = h["days"]["2026-01-02"]["quality"]["gpu"]
    # Through 3100 ms the first 0.5 s of the gap was already settled.
    # Only actual NVML history covering the rest can clear its estimate.
    assert quality["interpolated"] == pytest.approx(0.5 if ring_start == 3000 else 0.8)
    assert bool(h["generation"].get("estimated")) == (ring_start > 3000)


def test_delete_within_one_millisecond_drops_only_pre_cutoff_completions():
    book = new_book()
    tick(book, point(0), point(1000))
    erase(book, "2026-01-02", "2026-01-02", T + 1000.5, UTC)
    assert type(book["last"]) is int
    tick(
        book,
        point(1000),
        point(4000),
        [
            request(800, 1000.25, 16, "old"),
            request(900, 1000.5, 23, "at"),
            request(1000.75, 1200, 7, "new"),
        ],
    )
    s = today(book)
    assert s["tokens"] == s["pricedTokens"] == 7
    assert s["seconds"] == pytest.approx(2.9995)
    assert s["genSeconds"] == pytest.approx(0.19925)


def test_delete_during_a_millisecond_preserves_a_subsequent_pause():
    book = new_book()
    tick(book, point(0), point(1000))
    erase(book, "2026-01-02", "2026-01-02", T + 1000.5, UTC)
    tick(book, point(1000), point(21000))
    assert today(book)["missing"] == pytest.approx(19.9995)
    assert book["days"]["2026-01-02"]["gaps"][0]["start"] == T + 1000.5
