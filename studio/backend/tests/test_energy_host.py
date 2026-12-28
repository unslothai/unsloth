# SPDX-License-Identifier: AGPL-3.0-only
"""Cross-account estimates must conserve the energy measured at the host."""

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

    def window(self, account, a, b):
        self.requests.append(
            dict(
                id = str(len(self.requests)),
                account_id = account,
                started_at = self.t / 1000 + a,
                finished_at = self.t / 1000 + b,
                status = "completed",
                completion_tokens = 1,
            )
        )

    def host_energy_snapshot(self, after):
        return dict(
            entries = self.requests[int(after or len(self.requests)) :],
            partial = self.partial,
            logging_enabled = self.enabled,
            cursor = str(len(self.requests)),
        )


def setup(tmp_path):
    db = EnergyStore(tmp_path / "host.sqlite3")
    hw = Shared()
    people = {"owner": ("admin", True), "x": ("Alice", True), "y": ("Bob", True)}

    def reopen():
        return EnergyService(db, hw, hw.sample, now = lambda: hw.t, directory = lambda: people.copy())

    srv = reopen()
    srv.configure(OWNER, PLAN, "UTC", 0)
    return hw, people, srv, reopen


def test_overlaps_multiple_requests_tariffs_and_deleted_account(tmp_path):
    hw, people, srv, reopen = setup(tmp_path)
    hw.window("x", 0, 2)
    hw.window("x", 0.6, 1.8)
    hw.window("y", 1, 2)
    hw.step()
    srv.tick()
    assert "host" not in srv.view(("x", "Alice"))
    for s in (srv, reopen()):
        view = s.view(OWNER)
        host = view["host"]
        assert host["kwh"] == pytest.approx(600 / 3600000)
        assert host["cost"] == pytest.approx((2 + 8 + 8) * 200 / 3600000)
        assert sum(row["cost"] for row in host["rows"]) == pytest.approx(host["cost"])
        assert sum(row["kwh"] for row in host["rows"]) == pytest.approx(host["kwh"])
        rows = {r["label"] or r["kind"]: r for r in host["rows"]}
        assert rows["Alice"]["cost"] == pytest.approx(6 * 200 / 3600000)
        assert rows["Bob"]["cost"] == pytest.approx(4 * 200 / 3600000)
        assert rows["idle"]["cost"] == pytest.approx(8 * 200 / 3600000)
        assert "split" not in str(view["history"])
        assert view["totals"]["Today"]["tokens"] == 0
    del people["x"]
    people["z"] = ("Alice", True)
    hw.step()
    srv.tick()
    rows = srv.view(OWNER)["host"]["rows"]
    assert not any(row["label"] == "Alice" for row in rows)
    assert sum(r["cost"] for r in rows if r["kind"] == "retired") == pytest.approx(
        6 * 200 / 3600000
    )
    srv.delete(OWNER, "0000-01-01", "9999-12-31", 1)
    assert reopen().view(OWNER)["host"]["kwh"] == 0


@pytest.mark.parametrize("event", ["partial", "disabled"])
def test_missing_log_is_not_idle_or_personal_spending(tmp_path, event):
    hw, people, srv, reopen = setup(tmp_path)
    hw.window("x", 0, 2)
    hw.partial = event == "partial"
    hw.enabled = event != "disabled"
    hw.step()
    srv.tick()
    data = reopen().view(OWNER)["host"]
    assert [r["kind"] for r in data["rows"]] == ["unknown"]
    assert data["rows"][0]["kwh"] == pytest.approx(data["kwh"])


def test_lag_and_unpriced_meter(tmp_path):
    hw, people, srv, reopen = setup(tmp_path)
    srv.configure(OWNER, dict(PLAN, rates = ["", ""]), "UTC", 1)
    srv.sampler = lambda: dict(hw.sample(), cpuStamp = hw.t - 1500)
    hw.window("x", 1, 2.5)
    hw.step()
    srv.tick()
    hw.step()
    srv.tick()
    result = reopen().view(OWNER)["host"]
    assert result["kwh"] == pytest.approx(4.5 * 200 / 3600000)
    assert result["cost"] == 0
    assert result["unpriced"] == pytest.approx(result["kwh"])
    rows = {r["label"] or r["kind"]: r for r in result["rows"]}
    assert rows["Alice"]["unpriced"] == pytest.approx(1.5 * 200 / 3600000)
    assert rows["idle"]["unpriced"] == pytest.approx(3 * 200 / 3600000)


def test_rollback_does_not_replay_old_request_in_new_epoch(tmp_path):
    hw, _, srv, _ = setup(tmp_path)
    hw.window("x", 0.5, 2)
    hw.t -= 3000
    hw.mono += 3000
    srv.tick()
    for _ in range(2):
        hw.step()
        srv.tick()
    host = srv.view(OWNER)["host"]
    assert host["missing"] == 3
    assert [row["kind"] for row in host["rows"]] == ["idle"]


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
            AccountContext(*OWNER),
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
    assert personal["kwh"] == pytest.approx(0.1 * 200 / 3600000)
