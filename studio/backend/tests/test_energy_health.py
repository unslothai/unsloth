# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Server health tracks transactions, not the age of a sensor or web tab."""

from contextlib import contextmanager
from datetime import datetime, timezone

import pytest

from test_energy_host import OWNER, PLAN, setup
from utils.energy_math import empty_sum
from utils.energy_store import Conflict


def epoch(day):
    return int(datetime.fromisoformat(day).replace(tzinfo = timezone.utc).timestamp() * 1000)


def test_failed_batch_never_publishes_saved_at(tmp_path, monkeypatch):
    hw, _, service, reopen = setup(tmp_path)
    before = hw.t
    assert service.view(OWNER)["health"]["savedAt"] == before
    original = service.store.batch

    @contextmanager
    def fail_commit():
        with original() as conn:
            yield conn
            raise OSError("failed commit")

    with monkeypatch.context() as patch:
        patch.setattr(service.store, "batch", fail_commit)
        hw.step()
        service.tick()
        status = service.view(OWNER)
        assert status["error"] and status["health"]["delayed"]
        assert status["health"]["savedAt"] == before
        assert reopen().view(OWNER)["health"]["savedAt"] == before

    hw.step()
    service.tick()
    health = service.view(OWNER)["health"]
    assert not health["delayed"] and health["savedAt"] == hw.t
    assert reopen().view(OWNER)["health"] == health
    assert service.view(OWNER)["totals"]["Today"]["seconds"] == 6


def test_silent_stall_uses_monotonic_time_and_disable_is_not_an_outage(tmp_path):
    hw, _, service, _ = setup(tmp_path)
    current = service.monotonic()
    service.monotonic = lambda: current
    hw.t += 3600000
    current += 7
    assert not service.view(OWNER)["health"]["delayed"]
    hw.t -= 7200000
    current += 10
    assert service.view(OWNER)["health"]["delayed"]
    hw.step()
    service.configure(OWNER, dict(PLAN, enabled = False), "UTC", 1)
    current += 86400
    assert not service.view(OWNER)["health"]["delayed"]


@pytest.mark.parametrize("now,prev", [("2026-01-01", "2025-12-31"), ("2024-03-01", "2024-02-29")])
def test_comparison_midnight_cache_and_delete(tmp_path, now, prev):
    hw, _, service, reopen = setup(tmp_path, epoch(now) - 2000)
    assert service.view(OWNER)["health"]["dayBefore"] is None
    hw.step()
    service.tick()
    snap = service.view(OWNER)
    h = snap["health"]
    assert h["yesterday"] == prev and h["previousMonth"] == prev[:7]
    assert h["dayBefore"]["seconds"] == 2 and snap["totals"]["Today"]["seconds"] == 1
    assert h["monthBefore"]["kwh"] == h["dayBefore"]["kwh"] > 0
    assert h["monthBefore"]["cost"] == h["dayBefore"]["cost"] > 0
    h["dayBefore"]["cost"] = -1
    assert service.view(OWNER)["health"]["dayBefore"]["cost"] > 0
    assert reopen().view(OWNER)["health"]["dayBefore"]["seconds"] == 2
    deleted = service.delete(OWNER, prev, prev, 1)
    assert deleted["health"]["dayBefore"] is None and deleted["health"]["monthBefore"] is None
    assert deleted["totals"]["Today"]["seconds"] == 1


def test_comparison_includes_missing_and_free_days_but_no_other_month(tmp_path):
    hw, _, svc, _ = setup(tmp_path, epoch("2026-03-02"))
    meter = next(iter(svc.meters.values()))
    days = meter.disk["history"]["days"]
    for day, cost in [("2026-01-31", 999), ("2026-02-01", 2), ("2026-02-28", 3), ("2026-03-01", 0)]:
        days[day] = dict(
            sum = dict(empty_sum(), seconds = 100, cost = cost, missing = 2 if cost == 2 else 0),
            session = "old",
        )
    meter.cache.clear()
    h = svc.view(OWNER)["health"]
    assert h["monthBefore"]["cost"] == 5 and h["monthBefore"]["missing"] == 2
    assert h["dayBefore"]["cost"] == 0
    hw.step(86400000)
    assert svc.view(OWNER)["health"]["dayBefore"] is None


@pytest.mark.parametrize("missing", [0, 3])
def test_interpolated_readings_do_not_count_as_missing_seconds(tmp_path, missing):
    _, _, svc, _ = setup(tmp_path)
    today = svc.view(OWNER)["today"]
    meter = next(iter(svc.meters.values()))
    meter.disk["history"]["days"][today] = dict(
        sum = dict(empty_sum(), seconds = 20, estimated = True, missing = missing)
    )
    report = svc.gaps(OWNER, today, 1)
    assert report["estimated"] is True
    assert report["missing"] == missing
    assert report["measured"] == 20
    assert report["rows"] == []


def test_gaps_read_is_scoped_does_not_sample_and_handles_legacy_days(tmp_path):
    hw, _, service, _ = setup(tmp_path)
    today = service.view(OWNER)["today"]
    meter = next(iter(service.meters.values()))
    meter.disk["history"]["days"][today] = dict(sum = dict(empty_sum(), missing = 5, seconds = 17))
    reads = hw.reads
    assert service.gaps(OWNER, today, 1) == dict(
        day = today,
        revision = 1,
        timezone = "UTC",
        missing = 5,
        measured = 17,
        estimated = False,
        rows = [],
        truncated = False,
    )
    assert service.gaps(OWNER, "2020-01-01", 1)["missing"] == 0
    with pytest.raises(PermissionError):
        service.gaps(("x", "Alice"), today, 1)
    with pytest.raises(Conflict):
        service.gaps(OWNER, today, 0)
    assert hw.reads == reads
