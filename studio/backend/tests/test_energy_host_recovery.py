# SPDX-License-Identifier: AGPL-3.0-only
"""Host accounting at the sensor/cursor boundary and across clock changes."""

from datetime import datetime, timezone

import pytest

from test_energy_host import OWNER, setup


@pytest.mark.parametrize("restart", [False, True])
def test_host_completions_between_sample_and_cursor_survive_once(tmp_path, restart):
    hw, _, service, reopen = setup(tmp_path)
    hw.window("owner", 1, 3.010, 123)
    hw.complete(OWNER, 0, 1, 3.010, 123)
    # Overlapping completions must not duplicate the unobserved suffix.
    hw.window("x", 2, 3.005, 67)
    hw.window("x", 2.5, 3.003, 5)
    hw.requests[1]["id"] = "private-request-id"
    hw.step()

    def delayed():
        point = hw.sample()
        hw.step(15)
        return point

    service.sampler = delayed
    service.tick()
    if restart:
        service = reopen()
        service.tick()
    else:
        service.sampler = hw.sample
    hw.step()
    service.tick()
    for reader in (service, reopen(), reopen()):
        view = reader.view(OWNER)
        assert view["totals"]["All time"]["tokens"] == 123
        assert view["host"] == dict(
            rows = [
                dict(kind = "user", label = "admin", tokens = 123, seconds = pytest.approx(2.01)),
                dict(kind = "user", label = "Alice", tokens = 72, seconds = pytest.approx(1.005)),
            ]
        )
    for file in tmp_path.glob("host.sqlite3*"):
        assert b"private-request-id" not in file.read_bytes()


@pytest.mark.parametrize("offset", [None, -3600, 3600])
def test_whole_request_between_sensor_and_cursor_survives_restart(tmp_path, offset):
    hw, _, service, reopen = setup(tmp_path)
    hw.window("x", 3.010, 3.125 + (offset or 0), 7)
    if offset is not None:
        hw.requests[-1].update(
            started_monotonic = hw.mono / 1000 + 3.010,
            finished_monotonic = hw.mono / 1000 + 3.125,
        )
    hw.step()
    service.tick()
    expected = [dict(kind = "user", label = "Alice", tokens = 7, seconds = pytest.approx(0.115))]
    assert reopen().view(OWNER)["host"]["rows"] == expected
    hw.t += (offset or 0) * 1000
    hw.step()
    service.tick()
    assert reopen().view(OWNER)["host"]["rows"] == expected


def test_member_only_recovery_at_midnight_and_deletion(tmp_path):
    midnight = int(datetime(2026, 12, 27, tzinfo = timezone.utc).timestamp() * 1000)
    hw, _, service, reopen = setup(tmp_path, midnight - 3125)
    hw.window("x", 2, 3.250, 7)
    hw.step()
    service.tick()
    hw.step(300)
    service = reopen()
    previous = service.usage(OWNER, "custom", "2026-12-26", "2026-12-26", 1)
    today = service.usage(OWNER, "today", None, None, 1)
    assert previous["rows"] == [dict(kind = "user", label = "Alice", tokens = 0, seconds = 1.125)]
    assert today["rows"] == [dict(kind = "user", label = "Alice", tokens = 7, seconds = 0.125)]
    assert not service.view(OWNER)["totals"]["All time"].get("partialTokens")
    service.delete(OWNER, "2026-12-27", "2026-12-27", 1)
    assert reopen().view(OWNER)["host"]["rows"] == previous["rows"]


@pytest.mark.parametrize("wall", [2500, 3000, 3500])
def test_host_time_tracks_elapsed_despite_clock_drift(tmp_path, wall):
    hw, _, service, reopen = setup(tmp_path)
    hw.window("owner", 0, wall / 1000, 123)
    hw.window("owner", 0.1, 2, 45)
    hw.complete(OWNER, 0, 0, wall / 1000, 123)
    hw.step()
    hw.t += wall - 3000
    service.tick()
    view = reopen().view(OWNER)
    assert view["totals"]["All time"]["genSeconds"] == pytest.approx(3)
    assert view["host"] == dict(
        rows = [dict(kind = "user", label = "admin", tokens = 168, seconds = pytest.approx(3))]
    )


def test_known_tokens_survive_a_clock_jump_once(tmp_path):
    hw, _, service, reopen = setup(tmp_path)
    hw.window("x", 0, 4.2, 123)
    hw.step()
    hw.t += 1200
    service.tick()
    assert reopen().view(OWNER)["host"]["rows"][0]["tokens"] == 123
    hw.requests.append(hw.requests[0].copy())
    hw.step()
    service.tick()
    view = reopen().view(OWNER)
    assert view["host"] == dict(
        rows = [dict(kind = "user", label = "Alice", tokens = 123, seconds = 0)], incomplete = True
    )


def test_monotonic_window_for_jump_and_overlapping_calls(tmp_path):
    hw, _, service, reopen = setup(tmp_path)
    # Requests span a wall jump. Their common elapsed window is exactly two seconds.
    for a, b, x, y in ((0.5, 3.2, 0.5, 2.0), (1.0, 3.7, 1.0, 2.5)):
        hw.window("x", a, b, 13)
        hw.requests[-1].update(
            started_monotonic = hw.mono / 1000 + x,
            finished_monotonic = hw.mono / 1000 + y,
        )
    hw.step()
    hw.t += 1200
    service.tick()
    result = reopen().view(OWNER)["host"]
    assert result["rows"] == [
        dict(kind = "user", label = "Alice", tokens = 26, seconds = pytest.approx(2.0))
    ]


def test_late_overlap_uses_original_elapsed_scale(tmp_path):
    hw, _, service, reopen = setup(tmp_path)
    hw.window("x", 1.75, 3.5, 1)
    hw.step()
    hw.t += 500
    service.tick()
    hw.window("x", -3.5, -0.5, 2)
    hw.step()
    service.tick()
    assert reopen().view(OWNER)["host"]["rows"] == [
        dict(kind = "user", label = "Alice", tokens = 3, seconds = pytest.approx(3))
    ]


def test_old_event_does_not_replay_after_rollback(tmp_path):
    hw, _, service, reopen = setup(tmp_path)
    hw.window("x", 1, 2, 7)
    hw.step()
    service.tick()
    hw.t -= 3000
    hw.mono += 3000
    service.tick()
    hw.requests.append(hw.requests[0].copy())
    hw.window("x", 1, 2, 3)
    hw.step()
    service.tick()
    assert reopen().view(OWNER)["host"] == dict(
        rows = [dict(kind = "user", label = "Alice", tokens = 10, seconds = 2)], incomplete = True
    )


@pytest.mark.parametrize("bad", [None, {"usage": {"x": [-1, 200]}}, {"usage": []}])
def test_corrupt_pending_usage_never_deletes_the_owner_checkpoint(tmp_path, bad):
    import json

    hw, _, service, reopen = setup(tmp_path)
    hw.window("x", 1, 3.125, 29)
    hw.complete(OWNER, 0, 1, 3.125, 123)
    hw.step()
    service.tick()
    with service.store.batch() as conn:
        history = json.loads(conn.execute("SELECT history FROM energy_meters").fetchone()[0])
        delta = history["_recovery"]["usage"]
        delta[next(iter(delta))] = bad
        conn.execute("UPDATE energy_meters SET history=?", (json.dumps(history),))
    result = reopen().view(OWNER)
    assert result["totals"]["All time"]["tokens"] == 123
    assert result["host"]["incomplete"]
    assert result["host"]["rows"] == [dict(kind = "user", label = "Alice", tokens = 0, seconds = 2)]


@pytest.mark.parametrize("initial", [False, True])
def test_private_monitor_time_and_member_checkpoint(tmp_path, monkeypatch, initial):
    from core.inference.api_monitor import ApiMonitor
    from test_api_monitor_energy import ALICE, start
    from test_energy_host import PLAN
    from test_energy_service import EnergyService, EnergyStore, Rig

    hw, monitor = Rig(), ApiMonitor()
    store = EnergyStore(tmp_path / "host.sqlite3")
    people = {"owner": ("admin", True), ALICE.account_id: ("Alice", True)}
    monkeypatch.setattr("core.inference.api_monitor.time.time", lambda: hw.t / 1000)
    monkeypatch.setattr("core.inference.api_monitor.time.monotonic", lambda: hw.mono / 1000)

    def reopen():
        return EnergyService(store, monitor, hw.sample, now = lambda: hw.t, directory = people.copy)

    service = reopen()
    if not initial:
        service.configure(OWNER, PLAN, "UTC", 0)
        hw.step(500)
        entry = start(monitor, ALICE, 11, done = False)
        hw.step(2500)
        hw.t += 500

    def complete():
        point = hw.sample()
        if initial:
            hw.step(10)
            key = start(monitor, ALICE, 11, done = False)
            hw.t -= 3600000
        else:
            key = entry
        hw.step(125)
        monitor.finish(key)
        return point

    service.sampler = complete
    if initial:
        service.configure(OWNER, PLAN, "UTC", 0)
    else:
        service.tick()
    row = reopen().view(OWNER)["host"]["rows"][0]
    expected = 0.125 if initial else 2.625
    assert row == dict(kind = "user", label = "Alice", tokens = 11, seconds = pytest.approx(expected))
