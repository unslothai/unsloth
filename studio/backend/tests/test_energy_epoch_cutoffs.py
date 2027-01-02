# SPDX-License-Identifier: AGPL-3.0-only
"""Request cutoffs in the live sampler's epoch and physical GPU identity."""

import pytest

from test_energy_host import OWNER, setup
from test_energy_math import PLAN, T, new_book, request, tick, today
from utils import energy_service
from utils.energy_service import hardware_sample


def _complete(
    hw,
    account,
    start,
    end,
    tokens,
    wall_adjustment = 0,
):
    hw.window(account, start, end, tokens)
    rows = [hw.requests[-1]]
    if account == OWNER[0]:
        hw.complete(OWNER, tokens, start, end, tokens)
        rows.append(hw.events[OWNER][-1])
    for row in rows:
        row.update(
            started_monotonic = hw.mono / 1000 + start,
            finished_monotonic = hw.mono / 1000 + end,
            started_at = row["started_at"] + wall_adjustment,
            finished_at = row["finished_at"] + wall_adjustment,
        )


def _usage(reader):
    view = reader.view(OWNER)
    total = view["totals"]["All time"]
    rows = {r["label"]: (r["tokens"], r["seconds"]) for r in view["host"]["rows"]}
    return total, rows


@pytest.mark.parametrize("adjustment", [0, -500, -999, -1200, -5000])
def test_new_calls_survive_clock_rollback_after_delete(tmp_path, adjustment):
    hw, _, service, reopen = setup(tmp_path)
    hw.step()
    service.tick()
    service.delete(OWNER, "0000-01-01", "9999-12-31", 1)
    hw.t += adjustment
    _complete(hw, "owner", 0.1, 0.4, 35)
    _complete(hw, "x", 0.1, 0.4, 101)
    hw.step()
    service.tick()
    hw.step()
    service.tick()

    for reader in (service, reopen()):
        total, rows = _usage(reader)
        assert total["tokens"] == 35
        assert rows["admin"] == pytest.approx((35, 0.3))
        assert rows["Alice"] == pytest.approx((101, 0.3))
        if abs(adjustment) <= 1000:
            assert total["pricedTokens"] == 35
            assert total["genSeconds"] == pytest.approx(0.3)


def test_late_pre_delete_callbacks_are_excluded_even_with_later_wall_time(tmp_path):
    hw, _, service, reopen = setup(tmp_path)
    hw.step()
    service.tick()
    service.delete(OWNER, "0000-01-01", "9999-12-31", 1)
    # A callback delivered late came from before a rollback at the delete boundary.
    _complete(hw, "owner", -0.4, -0.1, 19, wall_adjustment = 0.5)
    _complete(hw, "x", -0.4, -0.1, 25, wall_adjustment = 0.5)
    hw.step()
    service.tick()
    for reader in (service, reopen()):
        total, rows = _usage(reader)
        assert total["tokens"] == 0
        assert rows == {}


@pytest.mark.parametrize("adjustment", [-500, -1200])
def test_running_usage_after_delete_is_not_clipped_by_the_previous_clock(tmp_path, adjustment):
    hw, _, service, reopen = setup(tmp_path)
    hw.step()
    service.tick()
    service.delete(OWNER, "0000-01-01", "9999-12-31", 1)
    hw.t += adjustment
    hw.window("x", 0.1, None, 11)
    event = hw.requests[-1]
    event["started_monotonic"] = hw.mono / 1000 + 0.1
    hw.step()
    service.tick()
    assert _usage(service)[1]["Alice"] == pytest.approx((0, 2.9))
    event.update(
        finished_at = hw.t / 1000 + 0.1,
        finished_monotonic = hw.mono / 1000 + 0.1,
        status = "completed",
    )
    hw.requests.append(event.copy())
    hw.step()
    service.tick()
    assert _usage(reopen())[1]["Alice"] == pytest.approx((11, 3.0))


def test_sensor_cursor_race_at_erase_recovers_only_a_new_completion(tmp_path):
    hw, _, service, reopen = setup(tmp_path)
    hw.step()
    # The clock changed between the hardware sample and the cursor read.
    _complete(hw, "owner", 0.1, 0.4, 7, wall_adjustment = -0.5)
    service.delete(OWNER, "0000-01-01", "9999-12-31", 1)
    total, rows = _usage(reopen())
    assert total["tokens"] == 7
    assert rows["admin"] == pytest.approx((7, 0.3))
    hw.t -= 500
    hw.step()
    service.tick()
    for reader in (service, reopen()):
        total, rows = _usage(reader)
        assert total["tokens"] == 7
        assert rows["admin"] == pytest.approx((7, 0.3))


def test_unsettled_sensor_keeps_post_delete_completion_after_reload(tmp_path):
    hw, _, service, reopen = setup(tmp_path)
    hw.step()
    service.tick()
    service.delete(OWNER, "0000-01-01", "9999-12-31", 1)
    sampled = hw.t
    hw.t -= 500
    _complete(hw, "owner", 0.1, 0.4, 17)
    hw.step()
    service.sampler = lambda: dict(hw.sample(), cpuStamp = sampled)
    service.tick()
    total, rows = _usage(reopen())
    assert total["tokens"] == 17
    assert rows["admin"] == pytest.approx((17, 0.3))
    with service.store.batch() as conn:
        history = conn.execute("SELECT history FROM energy_meters").fetchone()[0]
        assert "_deletedMono" not in history and "finished_monotonic" not in history


@pytest.mark.parametrize("uuid", [None, "GPU-a", "GPU-b"])
@pytest.mark.parametrize("trace", [True, False])
def test_uuid_is_part_of_the_meter_device_identity(monkeypatch, uuid, trace):
    def observe(ms, uid):
        device = dict(index = 0, visible_ordinal = 0, name = "same", memory_total_gb = 12)
        if uid is not None:
            device["uuid"] = uid
        if not trace:
            device["power_draw_w"] = 20 if not ms else 300
        info = dict(available = True, backend = "cuda", devices = [device])
        monkeypatch.setattr(energy_service, "_now", lambda: T + ms)
        ring = [(T + i, 300) for i in range(-100, 3001, 100)] if trace and ms else []
        sample = hardware_sample(lambda: (info, None), lambda **kw: {}, lambda _: ring)
        return dict(sample, mono = ms)

    book = new_book()
    a, b = observe(0, "GPU-a" if uuid else None), observe(3000, uuid)
    tick(book, a, b, [request(1000, 2000)], dict(PLAN, mode = "gpu"))
    total = today(book)
    if uuid == "GPU-b":
        assert total["missing"] == 3
        assert total["gpu"] == total["pricedTokens"] == 0
    else:
        assert total["missing"] == 0
        assert total["pricedTokens"] == 50
