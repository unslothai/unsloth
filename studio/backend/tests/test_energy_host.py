# SPDX-License-Identifier: AGPL-3.0-only
"""Owner-only request usage is independent of the host's energy and tariff."""

import pytest

from test_energy_service import EnergyService, EnergyStore, PLAN, Rig


OWNER = ("owner", "admin")
PLAN = dict(
    PLAN, rates = ["2", "8"], slots = [dict(start = "00:00", zone = 0), dict(start = "01:01", zone = 1)]
)


class Shared(Rig):
    partial = False

    def __init__(self):
        super().__init__()
        self.t += 59000
        self.requests = []

    def window(
        self,
        account,
        a,
        b,
        tokens = 1,
    ):
        self.requests.append(
            dict(
                id = str(len(self.requests)),
                account_id = account,
                started_at = self.t / 1000 + a,
                finished_at = self.t / 1000 + b if b is not None else None,
                status = "completed" if b is not None else "running",
                completion_tokens = tokens,
            )
        )

    def host_energy_snapshot(self, after):
        return dict(
            entries = [
                r
                for i, r in enumerate(self.requests)
                if i >= int(after or len(self.requests)) or r["finished_at"] is None
            ],
            partial = self.partial,
            logging_enabled = self.enabled,
            cursor = str(len(self.requests)),
        )


def setup(tmp_path, start = None):
    db = EnergyStore(tmp_path / "host.sqlite3")
    hw = Shared()
    if start is not None:
        hw.t = start
    people = {"owner": ("admin", True), "x": ("Alice", True), "y": ("Bob", True)}

    def reopen():
        return EnergyService(db, hw, hw.sample, now = lambda: hw.t, directory = lambda: people.copy())

    srv = reopen()
    srv.configure(OWNER, PLAN, "UTC", 0)
    return hw, people, srv, reopen


def test_overlaps_multiple_requests_tariffs_and_deleted_account(tmp_path):
    hw, people, srv, reopen = setup(tmp_path)
    hw.window("x", 0, 2, 7)
    hw.window("x", 0.6, 1.8, 11)
    hw.window("y", 1, 2, 5)
    hw.step()
    srv.tick()
    assert "host" not in srv.view(("x", "Alice"))
    for s in (srv, reopen()):
        view = s.view(OWNER)
        host = view["totals"]["All time"]
        assert host["kwh"] == pytest.approx(600 / 3600000)
        assert host["cost"] == pytest.approx((2 + 8 + 8) * 200 / 3600000)
        assert view["host"] == dict(
            rows = [
                dict(kind = "user", label = "Alice", tokens = 18, seconds = 2),
                dict(kind = "user", label = "Bob", tokens = 5, seconds = 1),
            ]
        )
        assert "split" not in str(view["history"]) and "usage" not in str(view["history"])
        assert view["totals"]["Today"]["tokens"] == 0
    del people["x"]
    people["z"] = ("Alice", True)
    hw.window("z", 1, 1.5, 3)
    hw.step()
    srv.tick()
    rows = srv.view(OWNER)["host"]["rows"]
    assert [r for r in rows if r["label"] == "Alice"] == [
        dict(kind = "user", label = "Alice", tokens = 3, seconds = 0.5)
    ]
    assert [r for r in rows if r["kind"] == "retired"] == [
        dict(kind = "retired", label = "", tokens = 18, seconds = 2)
    ]
    srv.delete(OWNER, "0000-01-01", "9999-12-31", 1)
    assert reopen().view(OWNER)["host"] == {"rows": []}


@pytest.mark.parametrize("event", ["partial", "disabled"])
def test_missing_log_is_not_idle_or_personal_spending(tmp_path, event):
    hw, people, srv, reopen = setup(tmp_path)
    if event == "partial":
        hw.window("x", 0, 2)
    hw.partial = event == "partial"
    hw.enabled = event != "disabled"
    hw.step()
    srv.tick()
    data = reopen().view(OWNER)["host"]
    assert data["incomplete"]
    assert data["rows"] == (
        [dict(kind = "user", label = "Alice", tokens = 1, seconds = 2)] if event == "partial" else []
    )


def test_lag_and_unpriced_meter(tmp_path):
    hw, people, srv, reopen = setup(tmp_path)
    srv.configure(OWNER, dict(PLAN, rates = ["", ""]), "UTC", 1)
    srv.sampler = lambda: dict(hw.sample(), cpuStamp = hw.t - 1500)
    hw.window("x", 1, 2.5)
    hw.step()
    srv.tick()
    hw.step()
    srv.tick()
    view = reopen().view(OWNER)
    result = view["totals"]["All time"]
    assert result["kwh"] == pytest.approx(4.5 * 200 / 3600000)
    assert result["cost"] == 0
    assert result["unpriced"] == pytest.approx(result["kwh"])
    assert view["host"] == {"rows": [dict(kind = "user", label = "Alice", tokens = 1, seconds = 1.5)]}


def test_running_and_late_overlapping_requests_are_counted_once(tmp_path):
    hw, _, srv, reopen = setup(tmp_path)
    hw.window("x", 1, None, 100)
    hw.step()
    srv.tick()
    assert srv.view(OWNER)["host"]["rows"] == [
        dict(kind = "user", label = "Alice", tokens = 0, seconds = 2)
    ]
    # A callback for another request arrives late. Only its first half second
    # extends the union. The open request has now completed at second 4.
    hw.window("x", -2.5, -0.5, 3)
    active = hw.requests[0]
    active.update(finished_at = hw.t / 1000 + 1, completion_tokens = 13, status = "completed")
    hw.requests.append(active.copy())
    hw.step()
    srv.tick()
    hw.requests.append(active.copy())
    hw.step()
    srv.tick()
    assert reopen().view(OWNER)["host"] == dict(
        rows = [dict(kind = "user", label = "Alice", tokens = 16, seconds = 3.5)]
    )


def test_late_completion_after_deletion_does_not_restore_erased_usage(tmp_path):
    hw, _, srv, reopen = setup(tmp_path)
    hw.window("x", 1, 2, 7)
    hw.step()
    srv.tick()
    srv.delete(OWNER, "0000-01-01", "9999-12-31", 1)
    hw.window("x", -2.5, -0.5, 19)
    hw.window("x", -1, 0.5, 5)
    hw.step()
    srv.tick()
    assert reopen().view(OWNER)["host"] == dict(
        rows = [dict(kind = "user", label = "Alice", tokens = 5, seconds = 0.5)]
    )


def test_midnight_and_late_correction_change_archived_days_and_cached_report(tmp_path):
    from datetime import datetime, timezone

    midnight = int(datetime(2026, 12, 27, tzinfo = timezone.utc).timestamp() * 1000)
    hw, people, srv, reopen = setup(tmp_path, midnight - 2000)
    hw.window("x", 0.5, 2.5, 23)
    hw.window("y", 1.75, 2, 4)
    hw.step()
    srv.tick()
    assert srv.view(OWNER)["host"]["rows"][0]["seconds"] == 2
    hw.window("x", -3, -1.5, 2)
    hw.step()
    srv.tick()
    assert (
        srv.view(OWNER)["host"]
        == reopen().view(OWNER)["host"]
        == dict(
            rows = [
                dict(kind = "user", label = "Alice", tokens = 25, seconds = 2.5),
                dict(kind = "user", label = "Bob", tokens = 4, seconds = 0.25),
            ]
        )
    )
    result = srv.configure(OWNER, dict(PLAN, currency = "EUR"), "UTC", 1, archive = True)
    assert result["host"] == {"rows": []}
    archive = result["archives"][0]
    days = reopen().store.archive_page(OWNER[0], archive["id"], None, None, 0, 100, people = people)[
        "days"
    ]
    assert days[0]["rows"] == [
        dict(kind = "user", label = "Alice", tokens = 23, seconds = 0.5),
        dict(kind = "user", label = "Bob", tokens = 4, seconds = 0),
    ]
    assert days[1]["rows"] == [
        dict(kind = "user", label = "Alice", tokens = 2, seconds = 2),
        dict(kind = "user", label = "Bob", tokens = 0, seconds = 0.25),
    ]


def test_missing_tokens_failed_and_instant_requests_do_not_fabricate_counts(tmp_path):
    hw, _, srv, reopen = setup(tmp_path)
    hw.window("x", 1, 2, None)
    hw.window("y", 1, 1, 3)
    hw.requests[-1]["status"] = "failed"
    hw.step()
    srv.tick()
    assert reopen().view(OWNER)["host"] == dict(
        incomplete = True,
        rows = [
            dict(kind = "user", label = "Alice", tokens = 0, seconds = 1),
            dict(kind = "user", label = "Bob", tokens = 3, seconds = 0),
        ],
    )


def test_previous_allocations_never_become_usage_or_personal_json(tmp_path):
    from test_energy_store import disk
    from utils.energy_store import LIVE

    db = EnergyStore(tmp_path / "old.sqlite3")
    hw = Shared()
    prior = disk()
    day = prior["history"]["days"].pop("2025-01-01")
    day["split"] = {"private-id": [50, 25, 4]}
    prior["history"]["days"]["2026-12-27"] = day
    db.save(("owner", LIVE), prior, 0)
    srv = EnergyService(
        db,
        hw,
        hw.sample,
        now = lambda: hw.t,
        directory = lambda: {"owner": ("admin", True), "private-id": ("Alice", True)},
    )
    before = srv.view(OWNER)
    assert before["today"] == "2026-12-27"
    assert before["host"] == dict(rows = [], incomplete = True)
    assert "private-id" not in str(before) and "split" not in str(before)
    srv.tick()
    hw.window("private-id", 1, 2, 7)
    hw.step()
    srv.tick()
    after = srv.view(OWNER)
    assert after["host"] == dict(
        incomplete = True, rows = [dict(kind = "user", label = "Alice", tokens = 7, seconds = 1)]
    )
    assert "private-id" not in str(after) and "usage" not in str(after["history"])
    assert db.load(("owner", LIVE))["history"]["days"][before["today"]]["split"] == day["split"]


def test_disabled_meter_uses_current_names_and_hides_stale_labels_on_directory_error(tmp_path):
    hw, people, srv, _ = setup(tmp_path)
    hw.window("x", 0, 1, 21)
    hw.step()
    srv.configure(OWNER, dict(PLAN, enabled = False), "UTC", 1)
    people["x"] = ("Carol", True)
    people["z"] = ("Alice", True)
    assert srv.view(OWNER)["host"]["rows"] == [
        dict(kind = "user", label = "Carol", tokens = 21, seconds = 1)
    ]
    del people["x"]
    assert srv.view(OWNER)["host"]["rows"] == [dict(kind = "retired", label = "", tokens = 21, seconds = 1)]

    def offline():
        raise OSError("directory unavailable")

    srv.directory = offline
    assert srv.view(OWNER)["host"] == dict(rows = [], incomplete = True)


def test_browser_import_cannot_forge_usage_or_legacy_allocations(tmp_path):
    from test_energy_store import disk

    hw = Shared()
    db = EnergyStore(tmp_path / "import.sqlite3")
    srv = EnergyService(
        db, hw, hw.sample, now = lambda: hw.t, directory = lambda: {"owner": ("admin", True)}
    )
    source = disk()
    source["plan"]["enabled"] = False
    source["history"]["days"]["2025-01-01"].update(
        usage = {"owner": [42, 30]}, usageIncomplete = True, split = {"owner": [1, 2, 3]}
    )
    result = srv.migrate(OWNER, source)
    assert result["host"] == dict(rows = [])
    page = db.archive_page(
        OWNER[0], result["archives"][0]["id"], None, None, 0, 100, people = srv.people
    )
    assert "rows" not in page["days"][0] and "incomplete" not in page["days"][0]


def test_rollback_does_not_replay_old_request_in_new_epoch(tmp_path):
    hw, _, srv, _ = setup(tmp_path)
    hw.window("x", 0.5, 2)
    hw.t -= 3000
    hw.mono += 3000
    srv.tick()
    for _ in range(2):
        hw.step()
        srv.tick()
    view = srv.view(OWNER)
    assert view["totals"]["All time"]["missing"] == 3
    assert view["host"] == dict(rows = [], incomplete = True)


def test_no_background_auth_reads_when_disabled(tmp_path):
    hw = Shared()
    reads = []
    srv = EnergyService(
        EnergyStore(tmp_path / "idle.sqlite3"),
        hw,
        hw.sample,
        directory = lambda: reads.append(True) or {},
    )
    reads.clear()
    srv.tick()
    assert not reads and not hw.reads


def test_short_completion_between_initial_sensor_and_subscription(tmp_path, monkeypatch):
    from core.inference.api_monitor import ApiMonitor
    from utils.account_context import AccountContext, run_as

    hw = Rig()
    monitor = ApiMonitor()
    monkeypatch.setattr("core.inference.api_monitor.time.time", lambda: hw.t / 1000)

    def first_sample():
        point = hw.sample()
        hw.step(50)
        key = run_as(
            AccountContext(*OWNER, credential_gen = "session"),
            monitor.start,
            endpoint = "/chat",
            method = "POST",
            model = "local",
            prompt = "",
            subject = OWNER[1],
        )
        hw.step(100)
        monitor.set_usage(key, completion_tokens = 13)
        monitor.finish(key)
        return point

    db = EnergyStore(tmp_path / "short.sqlite3")
    srv = EnergyService(
        db, monitor, first_sample, now = lambda: hw.t, directory = lambda: {"owner": ("admin", True)}
    )
    srv.configure(OWNER, PLAN, "UTC", 0)
    srv.sampler = hw.sample
    hw.step(2850)
    srv.tick()
    view = srv.view(OWNER)
    assert view["totals"]["Today"]["tokens"] == 13
    personal = next(row for row in view["host"]["rows"] if row["kind"] == "user")
    assert personal == dict(kind = "user", label = "admin", tokens = 13, seconds = pytest.approx(0.1))
