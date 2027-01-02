# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Delayed hardware publications and the private generation clock."""

import pytest

from core.inference.api_monitor import ApiMonitor
from test_api_monitor_energy import ALICE, page, start
from test_energy_host import OWNER, setup
from test_energy_math import J, T, new_book, point, request, tick, today


@pytest.mark.parametrize("advance", [2900, 3000])
def test_nvml_can_complete_a_short_burst_inside_the_previous_poll(advance):
    h = new_book()
    trace = [(T + i, 320 if i == 2900 else 20) for i in range(0, advance + 1, 100)]
    mid = point(3000, gpu = 20, gpuTrace = trace[:29])
    tick(h, point(0, gpu = 20), mid, [request(2850, 2950)])
    tick(h, mid, point(6000, gpu = 20, gpuTrace = trace))
    # A 50 ms rising ramp from 170 W to 320 W. If the driver stops at
    # 2900 ms the previous 3000 ms poll still supplies a 20 W fallback.
    s = today(h)
    assert h["generation"]["gpu"] * J == pytest.approx(24.5)
    assert not h["generation"].get("estimated")
    assert s["gpu"] * J == pytest.approx(150)
    assert s["tokens"] == s["pricedTokens"] == 50
    assert s["estimated"]


@pytest.mark.parametrize("hole", [500, 600])
def test_known_nvml_pulse_survives_an_incomplete_overlapping_ring(hole):
    h = new_book()
    trace = [(T + i, 320 if 2100 <= i <= 2400 else 20) for i in range(0, 6001, 100)]
    mid = point(3000, 1500, gpu = 20, gpuTrace = trace[:31])
    tick(h, point(0, gpu = 20), mid, [request(2100, 2400)])
    partial = [p for p in trace if not T + 2000 < p[0] < T + 2000 + hole]
    tick(h, mid, point(6000, gpu = 20, gpuTrace = partial))
    assert h["generation"]["gpu"] * J == pytest.approx(96)
    assert today(h)["gpu"] * J == pytest.approx(240)
    assert not today(h).get("estimated")


@pytest.mark.parametrize("failure", ["no-sample", "no-power", "startup"])
def test_bill_only_the_recovered_package_run(failure):
    h = new_book()
    mid = point(3000, 2000 if failure == "no-power" else None, cpu = None)
    if failure == "startup":
        mid = point(0, cpu = None)
    else:
        tick(h, point(0), mid)
    end = point(6000, 6000, cpuTrace = [(T + 4000, 100), (T + 6000, 100)])
    tick(h, mid, end, [request(4300, 5900)])
    s = today(h)
    assert s["missing"] == pytest.approx(4)
    assert s["seconds"] == pytest.approx(2)
    assert s["cpu"] * J == pytest.approx(200)
    assert s["gpu"] * J == pytest.approx(240)
    assert s["kwh"] * J == pytest.approx(280)
    assert s["pricedTokens"] == 50
    assert s["genCost"] * J == pytest.approx(140 * 1.6 * 10)
    tick(h, end, point(9000))
    assert today(h)["seconds"] == pytest.approx(5)
    assert today(h)["pricedTokens"] == 50


@pytest.mark.parametrize("trace", [[(T + 6000, 100)], [(T + 1000, 100), (T + 6000, 100)]])
def test_single_or_distant_publication_cannot_establish_cpu_coverage(trace):
    h = new_book()
    tick(h, point(0, cpu = None), point(6000, cpuTrace = trace), [request(4300, 5900)])
    assert today(h)["missing"] == 6
    assert today(h)["pricedTokens"] == 0


@pytest.mark.parametrize("drift", [-500, 0, 500])
@pytest.mark.parametrize("overlap", [False, True])
def test_private_cost_and_host_time_follow_the_same_clock(tmp_path, drift, overlap):
    hw, _, service, _ = setup(tmp_path)
    hw.step()
    service.tick()
    for i, (start_ms, finish_ms) in enumerate([(200, 300), (240, 280)][: 1 + overlap]):
        hw.window("owner", start_ms / 1000, (finish_ms + drift) / 1000, 50)
        hw.complete(OWNER, i, start_ms / 1000, (finish_ms + drift) / 1000, 50)
        for row in (hw.requests[-1], hw.events[OWNER][-1]):
            row.update(
                started_monotonic = (hw.mono + start_ms) / 1000,
                finished_monotonic = (hw.mono + finish_ms) / 1000,
            )
    hw.step()
    hw.t += drift
    service.tick()
    view = service.view(OWNER)
    total = view["totals"]["Today"]
    assert view["host"]["rows"][0]["seconds"] == pytest.approx(0.1, abs = 1e-6)
    assert total["genSeconds"] == pytest.approx(0.1, abs = 1e-6)
    assert total["pricedTokens"] == 50 * (1 + overlap)
    assert total["genCost"] * J == pytest.approx(200 * 0.1 * 8, abs = 0.002)
    # The fixture begins at 01:00:59, one second before the tariff changes.
    assert total["cost"] * J == pytest.approx(200 * (1 * 2 + 5 * 8))


def test_private_generation_clock_never_leaks_to_the_public_feed():
    monitor = ApiMonitor()
    cursor = page(monitor, ALICE)["cursor"]
    key = start(monitor, ALICE, 7, done = False)
    for finished in (False, True):
        if finished:
            monitor.finish(key)
        internal = page(monitor, ALICE, cursor, server = True)["entries"][0]
        public = page(monitor, ALICE, cursor)["entries"][0]
        assert internal["started_monotonic"] > 0
        assert (internal["finished_monotonic"] is not None) == finished
        assert internal.keys() - public.keys() == {"started_monotonic", "finished_monotonic"}
        assert "account_id" not in internal
        assert page(monitor, ALICE, cursor, server = True)["entries"][0] == internal


@pytest.mark.parametrize("drift", [-500, 500])
def test_unsettled_running_start_survives_correction_between_polls(tmp_path, drift):
    hw, _, service, _ = setup(tmp_path)
    origin, mono = hw.t, hw.mono
    service.sampler = lambda: dict(hw.sample(), cpuStamp = origin)
    hw.complete(OWNER, 0, 2.6, 0, 0)
    row = hw.events[OWNER][-1]
    row.update(status = "running", finished_at = None, started_monotonic = (mono + 2600) / 1000)
    hw.step()
    hw.t += drift
    service.tick()
    service.sampler = hw.sample
    hw.complete(OWNER, 0, 0, 0.1, 50)
    hw.events[OWNER][-1].update(
        started_at = row["started_at"],
        started_monotonic = (mono + 2600) / 1000,
        finished_monotonic = (mono + 3100) / 1000,
    )
    hw.step()
    service.tick()
    result = service.view(OWNER)["totals"]["Generation"]
    assert result["genSeconds"] == pytest.approx(0.5)
    assert result["genCost"] * J == pytest.approx(200 * 0.5 * 8)
    assert result["tokens"] == result["pricedTokens"] == 50


@pytest.mark.parametrize(
    ("start_ms", "finish_ms", "drift", "joule_rate"),
    [(900, 990, 500, 0.09 * 2), (900, 1100, 500, 0.1 * (2 + 8)), (1020, 1100, -500, 0.08 * 8)],
)
def test_post_completion_clock_change_preserves_observed_tariff(
    tmp_path, start_ms, finish_ms, drift, joule_rate
):
    hw, _, service, _ = setup(tmp_path)
    hw.complete(OWNER, 0, start_ms / 1000, finish_ms / 1000, 50)
    hw.events[OWNER][-1].update(
        started_monotonic = (hw.mono + start_ms) / 1000,
        finished_monotonic = (hw.mono + finish_ms) / 1000,
    )
    hw.step()
    hw.t += drift
    service.tick()
    result = service.view(OWNER)["totals"]["Generation"]
    assert result["genSeconds"] == pytest.approx((finish_ms - start_ms) / 1000, abs = 1e-6)
    assert result["genCost"] * J == pytest.approx(200 * joule_rate, abs = 0.002)


def test_owner_tokens_and_host_share_the_actual_completion_date(tmp_path):
    midnight = T + 86400000
    hw, _, service, reopen = setup(tmp_path, start = midnight - 3000)
    hw.window("owner", 2.6, 2.9, 7)
    hw.complete(OWNER, 0, 2.6, 2.9, 7)
    for row in (hw.requests[-1], hw.events[OWNER][-1]):
        row.update(started_monotonic = hw.mono / 1000 + 2.6, finished_monotonic = hw.mono / 1000 + 2.9)
    hw.step()
    hw.t += 500
    service.tick()
    for reader in (service, reopen()):
        view = reader.view(OWNER)
        assert not view["error"]
        assert view["totals"]["Today"]["tokens"] == 0
        assert view["totals"]["All time"]["tokens"] == 7
        assert view["host"]["rows"][0]["tokens"] == 7
        assert reader.usage(OWNER, "today", None, None, 1)["rows"] == []


def test_dense_driver_history_replaces_a_delayed_smi_endpoint():
    h = new_book()
    mid = point(3000, 1500, gpu = 320)
    tick(h, point(0, gpu = 20), mid, [request(2950, 3000)])
    # The 320 W SMI value falls strictly between two new 20 W NVML knots.
    # Only the still-open suffix may be corrected.
    trace = [(T + i, 20) for i in range(-50, 6051, 100)]
    tick(h, mid, point(6000, gpu = 20, gpuTrace = trace))
    assert h["generation"]["gpu"] * J == pytest.approx(1)
    assert today(h)["gpu"] * J == pytest.approx(1.5 * (20 + 170) / 2 + 4.5 * 20)
