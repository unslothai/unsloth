# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Regressions for delayed GPU publications, sensor freshness and repeated midnight."""

import logging
import time
from datetime import datetime, timezone

import pytest

from utils.energy_math import erase, new_book, record
from utils.energy_service import EnergyService, hardware_sample
from utils.energy_store import EnergyStore

T = int(datetime(2026, 1, 2, tzinfo = timezone.utc).timestamp() * 1000)
J = 3_600_000
SCOPE = ("abc", "alice")
PLAN = dict(
    enabled = True,
    mode = "gpu",
    efficiency = 100,
    extra = 0,
    rates = ["8"],
    currency = "RUB",
    slots = [dict(start = "00:00", zone = 0)],
)


def point(
    ms,
    power = 200,
    stamp = None,
    **data,
):
    return dict(
        t = T + ms,
        mono = ms,
        gpu = power,
        gpuStamp = T + (ms if stamp is None else stamp),
        gpuSet = "physical:0",
        cpu = 100,
        **data,
    )


def tick(
    h,
    a,
    b,
    events = (),
    **options,
):
    record(h, PLAN, a, b, "test", events, tz = timezone.utc, **options)


def total(h):
    return h["days"]["2026-01-02"]["sum"]


@pytest.mark.parametrize("drop", [False, True])
def test_one_missing_smi_reading_does_not_discard_real_nvml_samples(monkeypatch, drop):
    from utils import energy_service

    h = new_book()
    for ms in (0, 3000, 6000, 9000):
        gpu = dict(
            backend = "cuda",
            available = True,
            devices = [dict(index = 0, power_draw_w = None if drop and ms == 3000 else 200)],
        )
        monkeypatch.setattr(energy_service, "_now", lambda: T + ms)
        trace = [(T + i, 200) for i in range(ms - 3200, ms + 1, 100)]
        b = hardware_sample(lambda: (gpu, {}), lambda **kw: {}, lambda _: trace)
        b["mono"] = ms
        if ms:
            tick(h, a, b)
        a = b
    s = total(h)
    assert s["seconds"] == 9 and s["missing"] == 0
    assert s["kwh"] * J == pytest.approx(1800)
    assert s["cost"] * J == pytest.approx(1800 * 8)


def test_absent_endpoint_requires_an_identifiable_covered_interval():
    trace = [(T + i, 200) for i in range(0, 3001, 100)]
    for b in (
        point(3000, None, gpuTrace = trace[3:]),
        point(3000, None, gpuTrace = trace[:-8]),
        point(3000, None, gpuTrace = trace[:6] + trace[13:]),
        {**point(3000, None, gpuTrace = trace), "gpuSet": "physical:1"},
    ):
        h = new_book()
        tick(h, point(0), b)
        assert total(h)["missing"] == 3 and total(h)["kwh"] == 0


def test_repeated_cache_does_not_charge_and_new_probe_settles_once():
    h = new_book()
    a = point(0)
    for ms in (3000, 6000, 9000):
        b = point(ms, stamp = 0)
        tick(h, a, b)
        assert h["last"] == T and not h["days"]
        a = b
    # The driver eventually reports 20 W. Interpolate from the original point.
    tick(h, a, point(12000, 20))
    s = total(h)
    assert s["seconds"] == 12 and s["missing"] == 0
    assert s["gpu"] * J == pytest.approx(110 * 12)
    assert s["cpu"] * J == pytest.approx(100 * 12)


def test_slow_driver_cache_preserves_original_publication_time(monkeypatch):
    import main
    import utils.hardware as hardware

    def device():
        return dict(available = True, backend = "cuda", devices = [dict(index = 0)])

    def utilization():
        return dict(backend = "cuda", devices = [dict(index = 0, power_draw_w = 200)])

    monkeypatch.setattr(hardware, "get_backend_visible_gpu_info", device)
    monkeypatch.setattr(hardware, "get_visible_gpu_utilization", utilization)
    monkeypatch.setattr(hardware, "get_vulkan_inference_gpu_info", lambda: None)
    monkeypatch.setattr(hardware, "get_mixed_vulkan_inference_gpu_info", lambda *_: None)
    monkeypatch.setattr(hardware, "get_cross_vendor_inference_gpu_info", lambda: None)
    monkeypatch.setattr(hardware, "get_apple_metal_inference_gpu_info", lambda: None)
    monkeypatch.setattr(hardware, "amd_driver_warning_report", lambda: {})
    monkeypatch.setattr(main, "_gguf_pin_support", lambda *a, **kw: (False, True))
    monkeypatch.setattr(main, "_system_gpu_cache", None)
    monkeypatch.setattr(main, "_system_gpu_probe_s", 0)
    now = T
    monkeypatch.setattr(time, "time_ns", lambda: now * 1_000_000)

    def read():
        return main._get_cached_system_gpu_info(logging.getLogger("test"), max_age_s = 1.0)

    a = hardware_sample(read, lambda **kw: {}, lambda _: [])
    now += 3000
    # Model 3 seconds of cache age and the spacing imposed by a 2.6 s read.
    main._system_gpu_probe_s = 2.6
    main._system_gpu_cache = (time.monotonic() - 3, main._system_gpu_cache[1])
    b = hardware_sample(read, lambda **kw: {}, lambda _: [])
    assert a["gpu"] == b["gpu"] == 200 and b["t"] == T + 3000
    assert a["gpuStamp"] == b["gpuStamp"] == T


def test_live_nvml_still_advances_while_the_instantaneous_value_is_cached():
    h = new_book()
    trace = [(T + i, 50) for i in range(-100, 3001, 100)]
    tick(h, point(0), point(3000, stamp = 0, gpuTrace = trace))
    assert total(h)["gpu"] * J == pytest.approx(150)


def test_no_extrapolation_when_stopping_with_cached_probe():
    h = new_book()
    tick(h, point(0), point(3000, stamp = 0))
    tick(h, point(3000, stamp = 0), point(4500, stamp = 0), finalize = True)
    assert total(h)["missing"] == 4.5 and total(h)["cost"] == 0


def test_cached_probe_before_start_only_bills_after_start():
    h = new_book()
    a = point(0, stamp = -2000)
    b = point(3000, stamp = -2000)
    tick(h, a, b)
    tick(h, b, point(6000, 40))
    assert total(h)["seconds"] == 6
    assert total(h)["gpu"] * J == pytest.approx((160 + 40) / 2 * 6)


def test_freshness_uses_both_sensor_times_independently(tmp_path, monkeypatch):
    from utils import energy_service

    class Monitor:
        def energy_snapshot(self, *args):
            return dict(logging_enabled = True, partial = False, entries = [], cursor = "0")

    now = T
    monkeypatch.setattr(energy_service, "_now", lambda: now)
    gpu = dict(
        available = True,
        devices = [dict(index = 0, power_draw_w = 200)],
        power_sampled_at_ms = T - 5000,
    )
    cpu = dict(sampled_at_ms = T - 7000, power_draw_w = 91)

    def sample():
        return hardware_sample(lambda: (gpu, {}), lambda **kw: cpu, lambda _: [])

    srv = EnergyService(EnergyStore(tmp_path / "sensor.db"), Monitor(), sample, now = lambda: now)
    srv.configure(SCOPE, PLAN, "UTC", 0)
    now = T + 1000
    assert srv.view(SCOPE)["sample"]["cpu"] == 91
    now = T + 2700
    reading = srv.view(SCOPE)["sample"]
    assert reading["cpu"] is None and reading["gpu"] == 200
    now = T + 4000
    assert srv.view(SCOPE)["sample"]["gpu"] is None


@pytest.mark.parametrize("late", [False, True])
def test_repeated_midnight_and_late_overlap_survive_erase_and_restart(tmp_path, late):
    h = new_book()
    for i in range(2):
        before, after = point(-3000), point(3000)
        if i:
            tick(h, after, dict(before, mono = 6000))
        row = dict(id = str(i), done = True, tokens = 50, start = T - 1000, end = T + 1000)
        tick(h, before, after, [row])
    if late:
        overlap = dict(id = "late", done = True, tokens = 7, start = T + 200, end = T + 600)
        tick(h, after, point(6000), [overlap])
    store = EnergyStore(tmp_path / "archive.sqlite3")
    store.save(SCOPE, dict(revision = 1, plan = PLAN, history = h), 0)
    restored = store.load(SCOPE)["history"]
    assert total(restored)["pricedTokens"] == (50 if late else 100)
    removed = ("2026-01-01", "2026-01-01")
    erase(restored, *removed, tz = timezone.utc)
    store.save(SCOPE, dict(revision = 2, plan = PLAN, history = restored), 1, delete_range = removed)
    restored = store.load(SCOPE)["history"]
    assert list(restored["days"]) == ["2026-01-02"]
    for field in ("run", "sum"):
        s = restored["days"]["2026-01-02"][field]
        assert s["tokens"] == (107 if late else 100)
        assert s["pricedTokens"] == s["genSeconds"] == s["genCost"] == 0
