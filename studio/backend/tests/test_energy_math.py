# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Window, tariff and request accounting without network access or real hardware."""

import json
from datetime import datetime, timedelta, timezone

import pytest

from utils.energy_math import empty_sum, erase, new_book, record


UTC = timezone.utc
T = int(datetime(2026, 1, 2, 0, 0, tzinfo = UTC).timestamp() * 1000)
J = 3_600_000
PLAN = dict(
    enabled = True,
    mode = "both",
    currency = "RUB",
    efficiency = 100,
    extra = 0,
    rates = ["10"],
    slots = [{"start": "00:00", "zone": 0}],
)


def point(
    ms,
    stamp = None,
    cpu = 100,
    gpu = 40,
    **data,
):
    sample = dict(t = T + ms, cpu = cpu, gpu = gpu, mono = ms, **data)
    if stamp is not None:
        sample["cpuStamp"] = T + stamp
    return sample


def request(
    start,
    end,
    tokens = 50,
    name = "r",
    partial = False,
):
    return dict(
        start = T + start,
        end = T + end,
        tokens = tokens or 0,
        done = tokens is not None,
        id = name,
        partial = partial,
    )


def tick(
    h,
    a,
    z,
    events = (),
    plan = PLAN,
    **options,
):
    options.setdefault("tz", UTC)
    return record(h, plan, a, z, "s", events, **options)


def today(h):
    return h["days"]["2026-01-02"]["sum"]


def test_wall_power_and_quota_after_a_tariff_change():
    plan = dict(
        PLAN,
        rates = ["2", "9,5"],
        slots = [{"start": "00:00", "zone": 0}, {"start": "07:00", "zone": 1}],
        efficiency = 80,
        extra = 20,
    )
    h = new_book()
    tick(h, point(-1500), point(1500), [request(-500, 500)], plan, tz = timezone(timedelta(hours = 7)))
    s = today(h)
    assert s["kwh"] * J == pytest.approx(600)
    assert s["cost"] * J == pytest.approx(300 * (2 + 9.5))
    assert s["genCost"] * J == pytest.approx(100 * (2 + 9.5))
    assert s["pricedTokens"] == 50
    assert s["meter"] == "both/20/80"
    assert h["days"]["2026-01-02"]["run"] == s
    assert h["_dirty"] == {"2026-01-02"}


def test_deferred_package_read_keeps_prior_tariff_and_original_publications():
    h = new_book()
    a = point(0, 0, cpu = 40)
    b = point(3800, 2000, cpu = 40)
    c = point(6800, 6000, cpu = 40, cpuTrace = [(T + 4000, 140)])
    plan = dict(PLAN, rates = ["2"])
    tick(h, a, b, plan = plan, edits = [dict(at = T + 3000, before = PLAN)])
    tick(h, b, c, [request(4000, 6000)], plan)
    assert h["generation"]["cpu"] * J == pytest.approx(180)
    assert today(h)["seconds"] == 6
    assert today(h)["cost"] * J == pytest.approx((240 + 25) * 10 + (240 + 175) * 2)


def test_different_currencies_never_share_a_cost_total():
    h = new_book()
    new = dict(PLAN, currency = "USD", rates = ["1"])
    tick(
        h, point(0), point(3000), [request(500, 2800)], new, edits = [dict(at = T + 1500, before = PLAN)]
    )
    assert today(h)["cost"] * J == pytest.approx(210)
    assert today(h)["unpriced"] * J == pytest.approx(210)
    assert today(h)["pricedTokens"] == 0


@pytest.mark.parametrize("poll", [7000, 7200])
def test_gpu_pulse_survives_cpu_lag_when_ring_start_advances(poll):
    h = new_book()
    first = point(0, 0)
    mid = point(3000, 2000, gpuTrace = [(T + i, 40) for i in range(0, 3001, 100)])
    trace = [
        (T + i, 340 if 4000 <= i <= 6000 else 40)
        for i in range(3000 + poll - 8000, 3001 + poll, 100)
    ]
    last = point(3000 + poll, 10000, gpuTrace = trace)
    tick(h, first, mid)
    tick(h, mid, last, [request(4000, 6000)])
    assert h["generation"]["gpu"] * J == pytest.approx(680)
    assert h["generation"]["cpu"] * J == pytest.approx(200)
    assert today(h)["gpu"] * J == pytest.approx(400 + 300 * 2.1)
    assert today(h)["missing"] == 0


def test_delayed_driver_and_cpu_boundaries_do_not_reopen_running_groups():
    h = new_book()
    plan = dict(PLAN, mode = "gpu")
    trace = [(T + i + 0.25, 340 if i == 3000 else 40) for i in range(-250, 6001, 250)]
    mid = point(3000, gpuTrace = trace[:-13])
    tick(h, point(0), mid, [request(2500, 3000, None)], plan)
    assert h["last"] == T + 2750
    tick(h, mid, point(6000, gpuTrace = trace), [request(2500, 3500)], plan)
    assert h["generation"]["gpu"] * J == pytest.approx(115)
    assert today(h)["pricedTokens"] == 50
    assert today(h)["genSeconds"] == pytest.approx(1)


@pytest.mark.parametrize("mode", ["both", "gpu", "cpu"])
def test_duplicate_cpu_publication_never_drops_unsettled_tail(mode):
    h = new_book()
    samples = [point(i * 3000, s) for i, s in enumerate([0, 2000, 2000, 8000, 12000])]
    for a, z in zip(samples, samples[1:]):
        tick(h, a, z, plan = dict(PLAN, mode = mode))
    assert today(h)["cpu"] * J == pytest.approx(1200)
    assert today(h)["gpu"] * J == pytest.approx(480)
    assert today(h)["seconds"] == 12


def test_thousand_parallel_requests_one_energy_charge_and_one_credit_each():
    h = new_book()
    events = [request(200, 2200, 8, str(i)) for i in range(1000)]
    tick(h, point(0), point(3000), events + events[:3])
    tick(h, point(3000), point(6000), events[-3:])
    assert today(h)["genSeconds"] == 2
    assert today(h)["tokens"] == today(h)["pricedTokens"] == 8000
    assert today(h)["genCost"] * J == pytest.approx(2800)


@pytest.mark.parametrize(
    "bad", [request(500, 500), request(500, 700, 0), request(500, 900, partial = True)]
)
def test_bad_parallel_request_only_taints_its_group(bad):
    h = new_book()
    tick(h, point(0), point(3000), [request(200, 1200, 40, "a"), bad, request(1200, 2500, 10, "b")])
    s = today(h)
    assert s["tokens"] == 50 + bad["tokens"]
    assert s["pricedTokens"] == 10
    assert s["genSeconds"] == pytest.approx(1.3)
    assert s["partialTokens"]


def test_midnight_tokens_and_erase_crossing_group_without_removing_later_pricing():
    h = new_book()
    tick(h, point(-3000), point(0), [request(-2500, -100, 25), request(-700, 0, None, "b")])
    tick(h, point(0), point(3000), [request(-700, 800, 30, "b"), request(1000, 2000, 7, "c")])
    assert h["days"]["2026-01-01"]["sum"]["tokens"] == 25
    assert today(h)["tokens"] == 37
    assert today(h)["pricedTokens"] == 62
    assert today(h)["carriedTokens"] == 25
    persisted = json.loads(json.dumps({k: v for k, v in h.items() if not k.startswith("_")}))
    erase(persisted, "2026-01-01", "2026-01-01", tz = UTC)
    assert today(persisted)["tokens"] == 37
    assert today(persisted)["pricedTokens"] == 7
    assert today(persisted)["genSeconds"] == pytest.approx(1)
    assert today(persisted)["genCost"] * J == pytest.approx(1400)


def test_deletion_never_resurrects_sensor_tail_or_delayed_completions():
    h = new_book()
    mid = point(1000, -1000)
    plan = dict(PLAN, mode = "gpu")
    tick(h, point(-2000, -2000), mid, plan = plan)
    erase(h, "2026-01-01", "2026-01-01", T + 1100, UTC)
    tick(
        h, mid, point(4000, 4000), [request(-1200, -500, 700), request(1300, 2400, 50, "new")], plan
    )
    assert "2026-01-01" not in h["days"]
    assert today(h)["tokens"] == 50
    assert today(h)["cpu"] * J == pytest.approx(400)


def test_delete_current_day_preserves_only_new_measurements_and_tokens():
    h = new_book()
    tick(h, point(0), point(3000))
    erase(h, "2026-01-02", "2026-01-02", T + 3100, UTC)
    tick(h, point(3000), point(6000), [request(1000, 2000, 20), request(3500, 5200, 750, "new")])
    assert today(h)["tokens"] == 750
    assert today(h)["seconds"] == pytest.approx(2.9)


def test_clock_rollback_after_delete_accepts_events_in_new_epoch():
    h = new_book()
    tick(h, point(0), point(3000))
    erase(h, "2026-01-02", "2026-01-02", T + 3100, UTC)
    prev = {**point(-3594000), "mono": 6000}
    tick(h, point(3000), prev)
    tick(h, prev, {**point(-3591000), "mono": 9000}, [request(-3593800, -3593000)])
    s = h["days"]["2026-01-01"]["sum"]
    assert s["tokens"] == 50
    assert s["seconds"] == 3


def test_long_gap_across_active_request_counts_unpriced_completions_once():
    h = new_book()
    tick(h, point(0), point(3000), [request(500, 3000, None)])
    tick(h, point(3000), point(20000), [request(500, 20000, None), request(4500, 5000, 50, "b")])
    tick(h, point(20000), point(23000), [request(500, 22000, 750)])
    assert today(h)["tokens"] == 800
    assert today(h)["missing"] == 17
    assert today(h)["pricedTokens"] == 0
    assert h["generation"]["tokens"] == 750
    assert h["generation"]["incomplete"]


def test_late_metadata_replaces_latest_without_repricing():
    h = new_book()
    tick(h, point(0), point(3000), [request(500, 2000)])
    tick(h, point(3000), point(6000), uncertain = True)
    tick(h, point(6000), point(9000), [request(4000, 5200, 750, "late")])
    assert today(h)["tokens"] == 800
    assert today(h)["pricedTokens"] == 50
    assert h["generation"]["tokens"] == 750
    assert h["generation"]["incomplete"]


def test_clock_jump_excludes_energy_and_minor_drift_uses_elapsed_time():
    h = new_book()
    last = {**point(13000), "mono": 3000}
    tick(h, point(0), last, [request(11000, 12000)])
    tick(h, last, {**point(16500), "mono": 6000})
    assert today(h)["tokens"] == 50
    assert today(h)["missing"] == 3
    assert today(h)["seconds"] == pytest.approx(3)
    assert today(h)["cpu"] * J == pytest.approx(300)
    assert today(h)["gpu"] * J == pytest.approx(120)


@pytest.mark.parametrize("invalid", [None, float("nan"), -1, float("inf")])
def test_missing_device_and_changed_gpu_do_not_fabricate_energy(invalid):
    h = new_book()
    tick(h, point(0), point(3000, cpu = invalid), [request(500, 1500)])
    tick(h, point(3000, gpuSet = "1"), point(6000, gpuSet = "2"))
    assert today(h)["missing"] == 6
    assert today(h)["kwh"] == today(h)["pricedTokens"] == 0
    assert today(h)["tokens"] == 50


def test_finalize_marks_unresolved_interval_missing_and_keeps_tokens():
    h = new_book()
    tick(h, point(0, 0), point(3000, 2000), [request(2100, 2900)], finalize = True)
    assert today(h)["seconds"] == 2
    assert today(h)["missing"] == 1
    assert today(h)["tokens"] == 50
    assert today(h)["pricedTokens"] == 0
    assert not h["pending"]
    assert "days" in h and "tokens" in empty_sum()


@pytest.mark.parametrize("with_trace", [True, False])
def test_device_change_during_cpu_lag_cannot_be_filled_by_next_trace(with_trace):
    h = new_book()
    first = point(0, 0, gpuSet = "1")
    changed = point(3000, 2000, gpuSet = "2")
    trace = [(T + i, 40) for i in range(-500, 6001, 200)] + [(T + 6000, 40)] if with_trace else []
    tick(h, first, changed, [request(2200, 2500)])
    tick(h, changed, point(6000, 6000, gpuSet = "2", gpuTrace = trace))
    assert today(h)["seconds"] == pytest.approx(3)
    assert today(h)["missing"] == pytest.approx(3)
    assert today(h)["tokens"] == 50
    assert today(h)["pricedTokens"] == 0


def test_legacy_carried_tokens_are_invalidated_only_for_an_actual_deletion():
    h = new_book()
    tick(h, point(-3000), point(3000), [request(-500, 500)])
    s = today(h)
    s["carriedTokens"] = 20
    del s["crossing"]
    erase(h, "2025-12-26", "2025-12-26", tz = UTC)
    assert s["pricedTokens"] == 50
    erase(h, "2026-01-01", "2026-01-01", tz = UTC)
    assert s["pricedTokens"] == s["genCost"] == s["genSeconds"] == s["carriedTokens"] == 0
    assert s["partialTokens"]


def test_zero_and_blank_prices_have_distinct_generation_coverage():
    h = new_book()
    tick(h, point(0), point(3000), [request(500, 1200, 40)], dict(PLAN, rates = [""]))
    tick(h, point(3000), point(6000), [request(3500, 4200, 70, "free")], dict(PLAN, rates = ["0"]))
    s = today(h)
    assert s["cost"] == s["genCost"] == 0
    assert s["unpriced"] * J == pytest.approx(420)
    assert s["pricedTokens"] == 70
    assert s["tokens"] == 110
    assert not h["generation"]["incomplete"]


def test_new_completions_are_priced_after_partial_cursor_with_lag():
    h = new_book()
    mid = point(3000, 2000)
    tick(h, point(0), mid, [request(2200, 2800, 15, "partial")], uncertain = True)
    tick(h, mid, point(6000), [request(3300, 4500, 65, "good")])
    assert today(h)["tokens"] == 80
    assert today(h)["pricedTokens"] == 65
    assert today(h)["partialTokens"]
    assert not h["generation"]["incomplete"]


def test_late_completion_during_duplicate_publication_is_counted_once():
    h = new_book()
    mid = point(3000, 2000)
    event = request(500, 1400)
    tick(h, point(0), mid)
    duplicate = point(6000, 2000)
    tick(h, mid, duplicate, [event])
    tick(h, duplicate, point(9000), [event])
    assert today(h)["tokens"] == 50
    assert today(h)["pricedTokens"] == 0
    assert today(h)["partialTokens"]


@pytest.mark.parametrize("finalize", [True, False])
def test_completion_beyond_sample_is_never_silently_discarded(finalize):
    h = new_book()
    tick(h, point(0), point(3000), [request(2100, 6000)], finalize = finalize)
    assert today(h)["tokens"] == 50
    assert today(h)["pricedTokens"] == 0
    assert today(h)["partialTokens"]
    assert h["end"] <= h["last"]


def test_cpu_only_billing_recovers_gpu_diagnostics_after_delayed_nvml_tail():
    h = new_book()
    plan = dict(PLAN, mode = "cpu")
    trace = [(T + i, 40) for i in range(-250, 6001, 250)]
    mid = point(3000, gpuTrace = trace[:-13])
    tick(h, point(0), mid, [request(2500, 3000)], plan)
    assert today(h)["seconds"] == 3
    assert today(h)["gpu"] * J == pytest.approx(110)
    tick(h, mid, point(6000, gpuTrace = trace), plan = plan)
    assert today(h)["gpu"] * J == pytest.approx(240)
    assert h["generation"]["gpu"] * J == pytest.approx(20)
    assert today(h)["cost"] * J == pytest.approx(6000)
    assert today(h)["seconds"] == 6


def test_cpu_outage_is_not_bridged_by_the_unsettled_gpu_tail():
    h = new_book()
    trace = [(T + i, 40) for i in range(-250, 9001, 250)]
    a = point(0)
    missing = point(3000, cpu = None, gpuTrace = trace[:-25])
    recovered = point(6000, 5000, cpu = 140, gpuTrace = trace[:-13])
    final = point(9000, 9000, cpu = 60, gpuTrace = trace[5:])
    tick(h, a, missing)
    tick(h, missing, recovered)
    tick(h, recovered, final, [request(5800, 5950)])
    assert today(h)["seconds"] == pytest.approx(3)
    assert today(h)["missing"] == pytest.approx(6)
    assert today(h)["pricedTokens"] == 0
    assert today(h)["cpu"] * J == pytest.approx((120 + 60) / 2 * 3)


@pytest.mark.parametrize("repeat", [False, True])
def test_cpu_recovery_preserves_measured_prefix_while_gpu_is_cached(repeat):
    h = new_book()
    samples = [
        point(0),
        point(3000, 2500, gpuStamp = T),
        point(6000, cpu = None, gpuStamp = T),
        point(9000, 7500, cpu = 140, gpuStamp = T),
    ]
    if repeat:
        samples.append(point(10500, 7500, cpu = 140, gpuStamp = T))
    samples.append(point(12000, cpu = 50))
    for a, b in zip(samples, samples[1:]):
        tick(h, a, b, [request(1000, 2000)] if a["t"] == T else [])
    # 0–2.5 s was measured before the outage. The resumed line falls
    # from 140 W at 7.5 s to 50 W at 12 s, but coverage starts at 9 s.
    s = today(h)
    assert s["seconds"] == 5.5 and s["missing"] == 6.5
    assert s["cpu"] * J == pytest.approx(250 + (110 + 50) / 2 * 3)
    assert s["gpu"] * J == pytest.approx(480)
    assert s["kwh"] * J == pytest.approx(490 + 40 * 5.5)
    assert s["tokens"] == s["pricedTokens"] == 50
    assert s["genCost"] * J == pytest.approx(1400)


@pytest.mark.parametrize("bad_history", [1, [None], [[0, 5], [1, -3]], [[0, True]]])
def test_bad_sensor_history_falls_back_to_real_endpoints(bad_history):
    h = new_book()
    tick(h, point(0), point(3000, cpuTrace = bad_history, gpuTrace = bad_history))
    assert today(h)["kwh"] * J == pytest.approx(420)


def test_invalid_stamp_does_not_stop_meter():
    h = new_book()
    tick(h, point(0), {**point(3000), "cpuStamp": "?"}, [request(2500, 2700)])
    assert today(h)["missing"] == 3
    assert today(h)["gpu"] * J == pytest.approx(120)
    assert today(h)["tokens"] == 50


def test_delete_today_does_not_discard_unsettled_part_of_yesterday():
    h = new_book()
    mid = point(500, -1000)
    tick(h, point(-2500), mid, [request(-900, -100)])
    erase(h, "2026-01-02", "2026-01-02", T + 500, UTC)
    tick(h, mid, point(3500))
    yesterday = h["days"]["2026-01-01"]["sum"]
    assert yesterday["seconds"] == pytest.approx(2.5)
    assert yesterday["pricedTokens"] == yesterday["tokens"] == 50
    assert today(h)["seconds"] == 3


@pytest.mark.parametrize("month, day, hour, rate", [(3, 8, 7, 9), (11, 1, 6, 2)])
def test_dst_jump_uses_each_local_tariff_and_actual_elapsed_time(month, day, hour, rate):
    from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

    try:
        tz = ZoneInfo("America/New_York")
    except ZoneInfoNotFoundError:
        pytest.skip("This OS lacks the optional IANA timezone database")
    shift = int(datetime(2026, month, day, hour, tzinfo = UTC).timestamp() * 1000) - T
    plan = dict(
        PLAN,
        rates = ["2", "5", "9"],
        slots = [
            {"start": "00:00", "zone": 0},
            {"start": "01:30", "zone": 1},
            {"start": "02:30", "zone": 2},
        ],
    )
    h = new_book()
    tick(h, point(shift - 1500), point(shift + 1500), plan = plan, tz = tz)
    s = next(iter(h["days"].values()))["sum"]
    assert s["seconds"] == 3
    assert s["missing"] == 0
    assert s["cost"] * J == pytest.approx(210 * (5 + rate))


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_sensor_loss_keeps_the_measured_prefix_independent_of_request_edges(device):
    # The two sensors end at different times. Coverage before a fault must
    # not depend on whether a request happened to end at the last reading.
    cpu, gpu = (2800, 2600) if device == "cpu" else (2000, 2800)
    mid = point(3000, cpu, gpuTrace = [(T + i, 40) for i in range(0, gpu + 1, 200)])
    for events in ([], [request(2650, 2800)]):
        h = new_book()
        tick(h, point(0), mid, events)
        tick(h, mid, point(6000, **{device: None}), finalize = True)
        s = today(h)
        assert s["seconds"] == pytest.approx(2.8)
        assert s["missing"] == pytest.approx(3.2)
        assert s[device] * J == pytest.approx(2.8 * (100 if device == "cpu" else 40))
        assert s["kwh"] * J == pytest.approx(392)


def test_adjacent_nvml_buffers_with_no_shared_knot_keep_the_pulse():
    h = new_book()
    mid = point(3000, 2000, gpuTrace = [(T + i, 40) for i in range(0, 3001, 100)])
    # The new 8 s ring starts 200 ms after the last known GPU publication.
    trace = [(T + i, 340 if 4000 <= i <= 6000 else 40) for i in range(3200, 11201, 100)]
    tick(h, point(0), mid)
    tick(h, mid, point(11200, 11000, gpuTrace = trace), [request(4000, 6000)])
    assert h["generation"]["gpu"] * J == pytest.approx(680)
    assert today(h)["gpu"] * J == pytest.approx(440 + 300 * 2.1)


def test_replayed_poll_preserves_unsettled_tokens_and_original_tariff():
    h = new_book()
    mid = point(3000, 2000)
    new = dict(PLAN, rates = ["2"])
    tick(h, point(0), mid, [request(2200, 2800)], new, edits = [dict(at = T + 3000, before = PLAN)])
    tick(h, point(0), mid, plan = new)
    tick(h, mid, point(6000), plan = new)
    assert today(h)["seconds"] == 6
    assert today(h)["tokens"] == today(h)["pricedTokens"] == 50
    assert today(h)["cost"] * J == pytest.approx(420 * (10 + 2))


def test_gap_applies_the_original_monotonic_scale_to_each_unsettled_poll():
    h = new_book()
    mid = {**point(3000, 2000), "mono": 3900}
    tick(h, point(0), mid)
    tick(h, mid, {**point(23000), "mono": 23900})
    assert today(h)["seconds"] == pytest.approx(2.6)
    assert today(h)["missing"] == pytest.approx(21.3)


@pytest.mark.parametrize("active", [True, False])
def test_late_overlapping_request_excludes_only_its_group(active):
    h = new_book()
    mid = point(3000)
    plain = request(100, 400, 3, "plain")
    main = request(1500, 3000 if active else 2800, None if active else 15, "main")
    late = request(1100, 2600, 10, "late")
    tick(h, point(0), mid, [plain, main])
    tick(h, mid, point(6000), [late, request(1500, 4000, 15, "main")] if active else [late])
    s = today(h)
    assert s["tokens"] == 28
    assert s["pricedTokens"] == 3
    assert s["genSeconds"] == pytest.approx(0.3)
    assert s["genCost"] * J == pytest.approx(420)
    assert h["generation"]["tokens"] == 25
    assert h["generation"]["incomplete"]
    assert s["seconds"] == 6


@pytest.mark.parametrize("mode, component, watts", [("cpu", "gpu", 40), ("gpu", "cpu", 100)])
def test_delayed_diagnostics_respect_fractional_request_edges(mode, component, watts):
    plan = dict(PLAN, mode = mode)
    h = new_book()
    trace = [(T + i, 40) for i in range(-250, 6001, 250)]
    mid = point(
        3000,
        2000 if mode == "gpu" else 3000,
        gpuTrace = trace[:-12] if mode == "gpu" else trace[:-13],
    )
    tick(h, point(0), mid, [request(2800.125, 2930.875)], plan)
    tick(h, mid, point(6000, gpuTrace = trace), plan = plan)
    assert h["generation"][component] * J == pytest.approx(watts * 0.13075)
    assert h["end"] == T + 2931
    assert h["start"] == T + 2800


def test_late_crossing_revokes_an_earlier_quote_once_and_keeps_newer_prices():
    h = new_book()
    requests = [request(-1300, -500, 7), request(-600, 500, 8, "b"), request(600, 1100, 9, "c")]
    tick(h, point(-2000), point(2000), requests)
    assert today(h)["carriedTokens"] == 7
    late = request(-100, 300, 11, "late")
    tick(h, point(2000), point(5000), [late])
    tick(h, point(5000), point(8000), [late])
    for s in (today(h), h["days"]["2026-01-02"]["run"]):
        assert s["tokens"] == 28
        assert s["pricedTokens"] == 9
        assert s["carriedTokens"] == 0
        assert "crossing" not in s
        assert s["genSeconds"] == pytest.approx(0.5)
        assert s["genCost"] * J == pytest.approx(700)
    assert h["generation"]["tokens"] == 9
    assert not h["generation"]["incomplete"]


def test_resume_after_clock_rollback_during_disable_starts_a_new_baseline():
    h = new_book()
    tick(h, point(0), point(3000), finalize = True)
    tick(h, point(-4000), point(-1000), [request(-2000, -1100)])
    s = h["days"]["2026-01-01"]["sum"]
    assert s["seconds"] == 3
    assert s["missing"] == 0
    assert s["pricedTokens"] == 50


def test_full_buffer_of_late_parallel_completions_removes_no_extra_energy():
    h = new_book()
    original = [request(2 * i + 1, 2 * i + 2, 1, str(i)) for i in range(1024)]
    late = [request(2 * i + 1.25, 2 * i + 1.5, 2, "late" + str(i)) for i in range(1024)]
    tick(h, point(0), point(3000), original)
    tick(h, point(3000), point(6000), late)
    s = today(h)
    assert s["tokens"] == 3072
    assert s["pricedTokens"] == s["genSeconds"] == s["genCost"] == 0
    assert s["kwh"] * J == pytest.approx(840)
    assert s["cost"] * J == pytest.approx(8400)


@pytest.mark.parametrize("duration", [450, 700])
def test_revoking_price_leaves_exact_midnight_group_on_disk(tmp_path, duration):
    from utils.energy_store import EnergyStore

    h = new_book()
    tick(
        h,
        point(-1000),
        point(3000),
        [request(-100, 100, 7), request(1200, 1200 + duration, 6, "later")],
    )
    tick(h, point(3000), point(6000), [request(1201, 1204, 3, "late")])
    store = EnergyStore(tmp_path / "meter.sqlite3")
    scope = ("a", "b")
    store.save(scope, dict(revision = 1, plan = PLAN, history = h), 0)
    persisted = store.load(scope)["history"]["days"]["2026-01-02"]
    for s in (persisted["run"], persisted["sum"]):
        assert s["pricedTokens"] == 7
        assert s["genSeconds"] == s["crossing"]["seconds"] == 0.2
        assert s["genCost"] == s["crossing"]["cost"]
        assert s["tokens"] == 16


@pytest.mark.parametrize("mode", ["cpu", "gpu", "both"])
@pytest.mark.parametrize("gap", ["before", "inside", "after"])
def test_nvml_gap_only_estimates_the_affected_segment(mode, gap):
    h = new_book()
    # A pulse entirely surrounded by valid readings must survive a gap
    # elsewhere in the ring, even if the request itself lasts only 1.1 s.
    skip = {"before": 0, "inside": 1000, "after": 2300}[gap]
    trace = [
        (T + i, 320 if 900 <= i <= 2000 else 20)
        for i in range(0, 3001, 100)
        if not skip < i < skip + 700
    ]
    tick(
        h,
        point(0, gpu = 20),
        point(3000, gpu = 20, gpuTrace = trace),
        [request(900, 2000, 100)],
        dict(PLAN, mode = mode),
    )
    assert h["generation"]["gpu"] * J == pytest.approx(352)
    assert today(h)["gpu"] * J == pytest.approx(420)
    assert today(h)["pricedTokens"] == 100
    assert today(h)["missing"] == 0
    assert bool(today(h).get("estimated")) == (mode != "cpu")
    assert bool(h["generation"].get("estimated")) == (mode != "cpu" and gap == "inside")


@pytest.mark.parametrize("gap", ["start", "end"])
def test_nvml_partial_ring_keeps_interior_and_interpolates_missing_edge(gap):
    h = new_book()
    trace = [
        (T + i, 320 if 900 <= i <= 2000 else 20)
        for i in range(700 if gap == "start" else 0, 2301 if gap == "end" else 3001, 100)
    ]
    tick(h, point(0, gpu = 20), point(3000, gpu = 20, gpuTrace = trace), [request(900, 2000)])
    assert today(h)["gpu"] * J == pytest.approx(420)
    assert h["generation"]["gpu"] * J == pytest.approx(352)
    assert today(h)["estimated"] and not h["generation"].get("estimated")


def test_nvml_gap_survives_delayed_cpu_even_if_next_ring_is_unavailable():
    h = new_book()
    trace = [(T + i, 40) for i in range(0, 3001, 100) if not 2100 < i < 2800]
    mid = point(3000, 2000, gpuTrace = trace)
    tick(h, point(0), mid, [request(2100, 2800)])
    assert not today(h).get("estimated")
    tick(h, mid, point(6000))
    assert h["generation"]["estimated"]
    assert today(h)["estimated"]
    assert today(h)["seconds"] == 6


@pytest.mark.parametrize("mode", ["cpu", "gpu", "both"])
@pytest.mark.parametrize("device, single", [("cpu", False), ("gpu", False), ("gpu", True)])
def test_six_second_poll_loses_previously_available_history(device, single, mode):
    h = new_book()
    before = point(0)
    step = 2000 if device == "cpu" else 100
    before[device + "Trace"] = [(T - step, before[device]), (T, before[device])]
    after = point(6000, cpuTrace = [], gpuTrace = [(T + 6000, 40)] if single else [])
    tick(h, before, after, [request(1500, 5500)], dict(PLAN, mode = mode))
    assert today(h)["seconds"] == 6 and today(h)["missing"] == 0
    assert today(h)["pricedTokens"] == 50
    assert today(h)["kwh"] * J == pytest.approx({"cpu": 600, "gpu": 240, "both": 840}[mode])
    assert bool(today(h).get("estimated")) == (mode in (device, "both"))
    assert bool(h["generation"].get("estimated")) == (mode in (device, "both"))


@pytest.mark.parametrize("mode", ["cpu", "gpu", "both"])
def test_stalled_nvml_ring_flags_only_the_smi_bridge(mode):
    h = new_book()
    plan = dict(PLAN, mode = mode)
    trace = [(T + i, 40) for i in range(0, 2801, 100)]
    mid = point(3000, gpuTrace = trace)
    tick(h, point(0), mid, [request(2200, 2800)], plan)
    assert not h["generation"].get("estimated")
    tick(h, mid, point(6000, gpuTrace = trace), [request(3400, 4600, name = "b")], plan)
    assert today(h)["gpu"] * J == pytest.approx(240)
    assert today(h)["pricedTokens"] == 100
    assert bool(today(h).get("estimated")) == (mode != "cpu")
    assert bool(h["generation"].get("estimated")) == (mode != "cpu")


def test_new_nvml_hole_must_not_discard_proven_pulse_in_delayed_tail():
    h = new_book()
    trace = [(T + i, 320 if 2100 <= i <= 2500 else 20) for i in range(0, 6001, 100)]
    mid = point(3000, 1500, gpu = 20, gpuTrace = trace[:31])
    tick(h, point(0, gpu = 20), mid, [request(2100, 2500)])
    partial = [p for p in trace if not T + 1800 < p[0] < T + 2700]
    tick(h, mid, point(6000, gpu = 20, gpuTrace = partial))
    assert h["generation"]["gpu"] * J == pytest.approx(128)
    assert not today(h).get("estimated")


def test_gap_in_midnight_request_flags_the_quote_on_its_completion_day():
    h = new_book()
    trace = [(T + i, 40) for i in range(-1500, 1501, 100) if not -1200 < i < -400]
    tick(h, point(-1500), point(1500, gpuTrace = trace), [request(-700, 500)])
    assert h["generation"]["estimated"]
    assert today(h)["genEstimated"] == 1
    assert not today(h).get("estimated")
    assert today(h)["pricedTokens"] == 50


@pytest.mark.parametrize("mode", ["cpu", "gpu", "both"])
@pytest.mark.parametrize("gap", ["start", "end"])
def test_six_second_cpu_trace_marks_only_missing_publications(mode, gap):
    h = new_book()
    # One missing 2 s publication leaves a 4 s segment either side of
    # a real peak. Integrate both sides, marking only the longer one.
    peak = 4000 if gap == "start" else 2000
    trace = [(T, 100), (T + peak, 200), (T + 6000, 100)]
    tick(
        h,
        point(0),
        point(6000, cpuTrace = trace),
        [request(0, 1000)],
        dict(PLAN, mode = mode),
    )
    assert today(h)["cpu"] * J == pytest.approx(900)
    assert today(h)["seconds"] == 6 and today(h)["missing"] == 0
    assert bool(today(h).get("estimated")) == (mode != "gpu")
    assert bool(h["generation"].get("estimated")) == (gap == "start" and mode != "gpu")


@pytest.mark.parametrize("trace", [[], [(T, 100), (T + 3000, 100), (T + 6000, 100)]])
def test_endpoint_only_and_regular_cpu_publications_have_no_trace_gap(trace):
    h = new_book()
    tick(h, point(0), point(6000, cpuTrace = trace), [request(1000, 5500)])
    assert today(h)["cpu"] * J == pytest.approx(600)
    assert not today(h).get("estimated") and not h["generation"].get("estimated")


def test_delayed_gpu_keeps_the_unsettled_cpu_estimate():
    h = new_book()
    mid = point(6000, gpuStamp = T + 2000, cpuTrace = [(T, 100), (T + 2000, 100), (T + 6000, 100)])
    tick(h, point(0), mid, [request(3500, 4000)])
    assert not today(h).get("estimated")
    tick(h, mid, point(9000))
    assert today(h)["estimated"] and h["generation"]["estimated"]
    assert today(h)["cpu"] * J == pytest.approx(900)


@pytest.mark.parametrize("mode", ["cpu", "gpu", "both"])
def test_one_missing_cpu_poll_can_be_recovered_from_continuous_history(mode):
    h = new_book()
    plan = dict(PLAN, mode = mode)
    mid = point(3000, cpu = None)
    tick(h, point(0), mid, [request(1000, 2500, 30)], plan)
    if mode == "gpu":
        assert today(h)["seconds"] == 3
    trace = [(T + i, 200 if i == 2000 else 100) for i in (0, 2000, 4000, 6000)]
    tick(h, mid, point(6000, 6000, cpuTrace = trace), [request(4000, 5800, 90, "next")], plan)
    s = today(h)
    assert s["seconds"] == 6
    assert s["missing"] == 0
    assert s["cpu"] * J == pytest.approx(800)
    assert s["gpu"] * J == pytest.approx(240)
    assert s["tokens"] == s["pricedTokens"] == 120
    assert s["kwh"] * J == pytest.approx({"cpu": 800, "gpu": 240, "both": 1040}[mode])


@pytest.mark.parametrize("source", ["missing", "no-trace", "sparse", "different"])
def test_cpu_wait_is_bounded_and_never_fills_an_unproven_break(source):
    h = new_book()
    mid = point(3000, cpu = None)
    tick(h, point(0), mid, [request(1000, 2000)])
    trace = [(T, 100), (T + 2000, 100), (T + 4000, 100), (T + 6000, 100)]
    if source == "different":
        trace[0] = (T, 120)
    if source == "sparse":
        del trace[1]
    if source == "no-trace":
        trace = []
    end = point(6000, cpu = None) if source == "missing" else point(6000, 6000, cpuTrace = trace)
    tick(h, mid, end)
    # A broken anchor cannot restore the first request. The independent
    # 4-6 s pair after the failed poll still proves those two seconds.
    recovered = 2 if source in ("different", "sparse") else 0
    assert today(h)["missing"] == 6 - recovered
    assert today(h)["tokens"] == 50
    assert today(h)["pricedTokens"] == 0
    assert today(h)["seconds"] == recovered
    assert today(h)["kwh"] * J == pytest.approx(recovered * 140)
    assert not h.get("_tail")


def test_cpu_absent_from_start_and_shutdown_never_wait_for_another_tick():
    for a, finalize in [(point(0, cpu = None), False), (point(0), True)]:
        h = new_book()
        tick(h, a, point(3000, cpu = None), finalize = finalize)
        assert today(h)["missing"] == 3
        assert not h.get("_tail")


def test_delete_then_resume_after_backward_clock_change_accepts_only_new_samples():
    h = new_book()
    tick(h, point(0), point(3600), [request(1500, 1900, 9, "old")])
    erase(h, "2026-01-02", "2026-01-02", T + 3600, UTC)
    tick(h, point(3600), point(4000), finalize = True)
    tick(
        h,
        point(1000),
        point(4000),
        [
            request(500, 700, 5, "old-before-restart"),
            request(1500, 1900, 9, "old"),
            request(1400, 1800, 15, "new"),
        ],
    )
    s = today(h)
    assert s["seconds"] == pytest.approx(3.4)
    assert s["tokens"] == s["pricedTokens"] == 15
    assert s["missing"] == 0
