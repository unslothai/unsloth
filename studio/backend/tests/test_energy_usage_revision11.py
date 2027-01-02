# SPDX-License-Identifier: AGPL-3.0-only
"""Activity calendars and bounded warm owner reports."""

from datetime import datetime, timezone

import pytest

from test_energy_host import OWNER, setup
from utils.energy_usage import report


MIDNIGHT = int(datetime(2026, 12, 27, tzinfo = timezone.utc).timestamp() * 1000)
PREVIOUS = "2026-12-26"
CURRENT = "2026-12-27"


def _event(
    hw,
    a,
    b,
    tokens = 7,
    offset = 0,
):
    hw.window("x", a + offset, b + offset, tokens)
    hw.requests[-1].update(
        started_monotonic = hw.mono / 1000 + a,
        finished_monotonic = hw.mono / 1000 + b,
    )


def _day(service, day):
    return service.usage(OWNER, "custom", day, day, 1)


def _alice(tokens, seconds):
    return [dict(kind = "user", label = "Alice", tokens = tokens, seconds = pytest.approx(seconds))]


@pytest.mark.parametrize(
    ("before", "correction", "offset", "day"),
    [
        (3000, 500, 0, PREVIOUS),  # wall clock advanced after completion
        (2500, -500, 0, CURRENT),  # rollback after completion
        (3050, 500, 0.5, CURRENT),  # wall clock advanced before the request
        (2450, -500, -0.5, PREVIOUS),
        (3000, 3600000, 0, PREVIOUS),
    ],
)
def test_finished_call_keeps_observed_calendar(tmp_path, before, correction, offset, day):
    hw, _, service, reopen = setup(tmp_path, MIDNIGHT - before)
    _event(hw, 2.6, 2.9, offset = offset)
    hw.step()
    hw.t += correction
    service.tick()
    other = CURRENT if day == PREVIOUS else PREVIOUS
    for reader in (service, reopen()):
        assert _day(reader, day)["rows"] == _alice(7, 0.3)
        assert _day(reader, other)["rows"] == []
        if abs(correction) <= 1000:
            assert not _day(reader, day).get("incomplete")
        assert reader.view(OWNER)["host"]["rows"] == _alice(7, 0.3)


def test_midnight_overlap_and_late_delivery_use_one_elapsed_union(tmp_path):
    hw, _, service, reopen = setup(tmp_path, MIDNIGHT - 2400)
    _event(hw, 2.1, 2.8)
    _event(hw, 2.3, 2.7)
    hw.step()
    hw.t += 500
    service.tick()
    assert _day(service, PREVIOUS)["rows"] == _alice(0, 0.3)
    assert _day(service, CURRENT)["rows"] == _alice(14, 0.4)
    # A third request started earlier in the previous poll and ended before midnight.
    _event(hw, -1.1, -0.65, offset = -0.5)
    hw.step()
    service.tick()
    reader = reopen()
    assert _day(reader, PREVIOUS)["rows"] == _alice(7, 0.5)
    assert _day(reader, CURRENT)["rows"] == _alice(14, 0.4)
    assert reader.view(OWNER)["host"]["rows"] == _alice(21, 0.9)


@pytest.mark.parametrize("start,end", [(2.3, 2.8), (0, 3.0), (3.01, 3.15)])
def test_unresolved_clock_step_inside_request_marks_both_dates(tmp_path, start, end):
    hw, _, service, reopen = setup(tmp_path, MIDNIGHT - (3600 if start > 3 else 3000))
    _event(hw, start, end)
    hw.requests[-1]["finished_at"] += 0.5
    hw.step()
    if start <= 3:
        hw.t += 500
    service.tick()
    reader = reopen()
    assert _day(reader, PREVIOUS)["incomplete"]
    assert _day(reader, CURRENT)["incomplete"]
    assert reader.view(OWNER)["host"]["rows"] == _alice(7, end - start)


def test_completion_corrects_provisional_running_day_on_disk(tmp_path):
    hw, _, service, reopen = setup(tmp_path, MIDNIGHT - 2900)
    origin = hw.mono / 1000
    hw.window("x", 2.7, None)
    hw.requests[-1].update(started_monotonic = origin + 2.7)
    hw.step()
    hw.t += 500
    service.tick()
    # The completion of this same call was delivered late. The wall clock
    # advanced only after the call had completed, before the previous poll.
    hw.requests[-1].update(
        finished_at = MIDNIGHT / 1000 - 0.05,
        finished_monotonic = origin + 2.85,
        status = "completed",
    )
    hw.requests.append(hw.requests[-1].copy())
    hw.step()
    service.tick()
    reader = reopen()
    assert _day(reader, PREVIOUS)["rows"] == _alice(1, 0.15)
    assert _day(reader, CURRENT)["rows"] == []


def test_alternating_owner_ranges_keep_recent_aggregates_without_caching_labels():
    class Days(dict):
        scans = 0

        def items(self):
            self.scans += 1
            return super().items()

    days = Days(
        {
            "2026-10-31": dict(usage = {"x": [2, 1]}),
            "2026-11-26": dict(usage = {"x": [3, 2]}),
            CURRENT: dict(usage = {"x": [5, 3]}),
        }
    )
    people = {"x": ("Alice", True)}
    cache = {}

    def read(month):
        return report(
            dict(days = days), CURRENT, cache, people, "custom", f"2026-{month:02}-01", CURRENT
        )["rows"]

    for month in (8, 9, 10, 11):
        assert read(month) == _alice(8 if month == 11 else 10, 5 if month == 11 else 6)
    assert days.scans == 4
    people["x"] = ("Renamed", True)
    days[CURRENT]["usage"]["x"] = [12, 4]
    for month in (11, 8, 11, 8):
        (row,) = read(month)
        assert row["label"] == "Renamed"
        assert row["tokens"] == (15 if month == 11 else 17)
    assert days.scans == 4
    people.clear()
    assert read(7) == [dict(kind = "retired", label = "", tokens = 17, seconds = 7)]
    assert read(8) == read(7)
    assert days.scans == 5
    assert read(9) == read(8)  # eviction of the least recently read range
    assert days.scans == 6


def test_range_cache_invalidated_for_all_periods_on_correction_and_delete(tmp_path):
    hw, _, service, _ = setup(tmp_path, MIDNIGHT - 2000)
    hw.window("x", 0.5, 2.5, 11)
    hw.step()
    service.tick()
    ranges = ("2026-10-01", "2026-11-01")

    def both(rev):
        return [service.usage(OWNER, "custom", first, CURRENT, rev)["rows"] for first in ranges]

    assert both(1) == [_alice(11, 2)] * 2
    hw.window("x", -3, -1.5, 2)
    hw.step()
    service.tick()
    assert both(1) == [_alice(13, 2.5)] * 2
    service.delete(OWNER, PREVIOUS, PREVIOUS, 1)
    assert both(2) == [_alice(11, 0.5)] * 2
