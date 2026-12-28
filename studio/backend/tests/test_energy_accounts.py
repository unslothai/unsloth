# SPDX-License-Identifier: AGPL-3.0-only
"""Lifecycle, accounting boundaries and cost isolation with disposable databases."""

from contextlib import closing
import sqlite3

import pytest

from test_energy_service import OTHER, PLAN, EnergyService, EnergyStore, Rig


OWNER = ("owner", "alice")


def directory():
    return {"owner": ("alice", True), "xyz": ("bob", True)}


def test_identity_follows_rename_reuse_and_retirement(tmp_path):
    people, hw = directory(), Rig()
    store = EnergyStore(tmp_path / "meter.sqlite3")

    def service():
        return EnergyService(
            store, hw, hw.sample, now = lambda: hw.t, directory = lambda: people.copy()
        )

    srv = service()
    srv.configure(OWNER, PLAN, "UTC", 0)
    hw.complete(OWNER, 1, tokens = 7)
    hw.step()
    srv.tick()
    renamed = ("owner", "carol")
    people["owner"] = ("carol", True)
    hw.events[renamed] = hw.events[OWNER]
    hw.complete(renamed, 2, tokens = 17)
    hw.step()
    srv.tick()
    assert srv.view(renamed)["totals"]["Today"]["tokens"] == 24
    assert len(srv.active) == 1
    people["owner"] = ("carol", False)
    hw.step()
    srv.tick()
    assert not srv.active
    assert not store.active()
    frozen = srv.view(renamed)["totals"]["All time"]
    people.pop("owner")
    people["new"] = ("carol", True)
    srv = service()
    for _ in range(2):
        hw.step()
        srv.tick()
    assert srv.view(("new", "carol"))["revision"] == 0
    assert srv.view(renamed)["totals"]["All time"] == frozen
    assert frozen["tokens"] == 24 and frozen["cost"] > 0
    assert not store.active()


def test_managed_account_never_resumes_a_second_host_meter(tmp_path):
    from test_energy_store import disk
    from utils.energy_store import LIVE

    people, hw = directory(), Rig()
    managed = ("xyz", "bob")
    db = EnergyStore(tmp_path / "existing.sqlite3")
    old = disk(2)
    db.save((managed[0], LIVE), old, 0)
    srv = EnergyService(db, hw, hw.sample, now = lambda: hw.t, directory = lambda: people.copy())
    assert not srv.active
    snapshot = srv.view(managed)
    assert snapshot["ownerOnly"] and "host" not in snapshot
    assert snapshot["plan"] == dict(old["plan"], enabled = False)
    with pytest.raises(PermissionError):
        srv.configure(managed, PLAN, "UTC", 1)
    with pytest.raises(PermissionError):
        srv.migrate(managed, old)
    hw.step()
    srv.tick()
    assert not hw.reads
    srv.configure(OWNER, PLAN, "UTC", 0)
    hw.step()
    srv.tick()
    assert srv.active == {(OWNER[0], LIVE)}
    assert srv.view(OWNER)["totals"]["Today"]["seconds"] == 3
    assert srv.view(managed)["totals"] == snapshot["totals"]
    assert db.load((managed[0], LIVE)) == old
    reads = hw.reads
    saved = srv.configure(managed, snapshot["plan"], "UTC", 1)
    assert saved["totals"] == snapshot["totals"]
    deleted = srv.delete(managed, "2025-01-01", "2025-01-01", 2)
    assert (
        deleted["totals"]["All time"]["missing"]
        == old["history"]["days"]["2025-01-02"]["sum"]["missing"]
    )
    assert hw.reads == reads


def test_archive_atomic_failure_and_no_cross_currency_sum(tmp_path):
    hw = Rig()
    db = EnergyStore(tmp_path / "meter.sqlite3")
    srv = EnergyService(db, hw, hw.sample, now = lambda: hw.t)
    srv.configure(OWNER, PLAN, "UTC", 0)
    hw.complete(OWNER, 1)
    hw.step()
    srv.tick()
    dollars = dict(PLAN, currency = "USD", rates = ["2"])
    with closing(sqlite3.connect(db.path)) as conn, conn:
        conn.execute(
            "CREATE TRIGGER fail BEFORE INSERT ON energy_archives BEGIN SELECT RAISE(ABORT, 'disk full'); END"
        )
    with pytest.raises(sqlite3.IntegrityError):
        srv.configure(OWNER, dollars, "UTC", 1, archive = True)
    assert db.load(OWNER)["plan"]["currency"] == "RUB"
    assert srv.view(OWNER)["archives"] == []
    with closing(sqlite3.connect(db.path)) as conn, conn:
        conn.execute("DROP TRIGGER fail")
    srv.configure(OWNER, dollars, "UTC", 1, archive = True)
    hw.step()
    srv.tick()
    view = EnergyService(db, hw, hw.sample, now = lambda: hw.t).view(OWNER)
    assert view["totals"]["All time"]["cost"] == pytest.approx(600 * 2 / 3600000)
    assert view["archives"][0]["cost"] == pytest.approx(600 * 8 / 3600000)
    assert view["archives"][0]["currency"] == "RUB" and view["archives"][0]["tokens"] == 50
    assert not srv.view(OTHER)["archives"]


@pytest.mark.parametrize("change", ["currency", "zone"])
def test_completion_during_boundary_survives_restart(tmp_path, change):
    hw = Rig()
    db = EnergyStore(tmp_path / "meter.sqlite3")

    def boundary():
        point = hw.sample()
        hw.complete(OWNER, 1, start = 0.1, end = 0.3, tokens = 73)
        hw.step(2000)
        return point

    srv = EnergyService(db, hw, hw.sample, now = lambda: hw.t, final_sampler = boundary)
    srv.configure(OWNER, dict(PLAN, rates = [""]), "UTC", 0)
    hw.step()
    plan = dict(PLAN, currency = "USD" if change == "currency" else "RUB")
    srv.configure(OWNER, plan, "+01:00" if change == "zone" else "UTC", 1, archive = True)
    assert EnergyService(db, hw, hw.sample).view(OWNER)["totals"]["All time"]["tokens"] == 73
    hw.step()
    srv.tick()
    for svc in (srv, EnergyService(db, hw, hw.sample)):
        total = svc.view(OWNER)["totals"]["All time"]
        assert total["tokens"] == 73
        assert total["pricedTokens"] == 73
        assert total["genCost"] == pytest.approx(0.2 * 200 * 8 / 3600000)


def test_batch_commits_and_shutdown(tmp_path, monkeypatch):
    from storage import sqlite_gate

    hw = Rig()
    db = EnergyStore(tmp_path / "meter.sqlite3")
    srv = EnergyService(db, hw, hw.sample, now = lambda: hw.t)
    scopes = [(str(i), str(i)) for i in range(70)]
    for scope in scopes:
        srv.configure(scope, PLAN, "UTC", 0)
    trace = []
    connect = sqlite_gate.connect

    def counted(*args, **kwargs):
        conn = connect(*args, **kwargs)
        conn.set_trace_callback(lambda sql: trace.append(sql) if sql == "BEGIN IMMEDIATE" else None)
        return conn

    monkeypatch.setattr(sqlite_gate, "connect", counted)
    hw.step()
    srv.tick(finalize = True)
    assert 0 < len(trace) <= 3
    for scope in scopes:
        row = next(iter(db.load(scope)["history"]["days"].values()))
        assert row["sum"]["seconds"] == 3


def test_retirement_retries_same_revision_even_if_reactivated(tmp_path):
    from utils.energy_store import LIVE

    people, hw = directory(), Rig()
    db = EnergyStore(tmp_path / "retiring.sqlite3")
    srv = EnergyService(db, hw, hw.sample, now = lambda: hw.t, directory = lambda: people.copy())
    srv.configure(OWNER, PLAN, "UTC", 0)
    hw.step()
    srv.tick()
    people["owner"] = ("alice", False)
    with closing(sqlite3.connect(db.path)) as conn:
        conn.execute("BEGIN IMMEDIATE")
        hw.step()
        srv.tick()
        frozen = srv.view(OWNER)
        assert frozen["error"] and not frozen["plan"]["enabled"]
    people["owner"] = ("alice", True)
    for _ in range(3):
        hw.step()
        srv.tick()
    assert not srv.active
    assert not srv.view(OWNER)["error"]
    assert srv.view(OWNER)["totals"] == frozen["totals"]
    assert db.load(("owner", LIVE))["revision"] == frozen["revision"]


def test_existing_names_archived_in_place_once(tmp_path):
    from utils.energy_store import LIVE
    from test_energy_store import disk

    people = directory()
    db = EnergyStore(tmp_path / "legacy.sqlite3")
    db.save(OWNER, disk(3), 0)
    db.save(("owner", "older"), disk(1), 0)
    before = db.load(OWNER)
    for _ in range(2):
        assert db.open_ledgers(people) == {("owner", LIVE)}
        assert db.active() == [("owner", LIVE)]
        assert db.load(OWNER) == before
        assert not db.load(("owner", LIVE))["history"]["days"]
        assert db.load(("owner", LIVE))["plan"] == before["plan"]
        assert len(db.archives("owner")) == 2
        assert not db.archives("xyz")
    for old in db.archives("owner"):
        db.delete_archive("owner", old["id"], "0001-01-01", "9999-12-31", old["revision"])
    db.open_ledgers(people)
    assert not db.archives("owner")
    assert db.load(("owner", LIVE))["plan"] == before["plan"]


def test_short_deactivation_cannot_charge_across_an_invisible_pause(tmp_path):
    hw = Rig()
    people = directory()
    srv = EnergyService(
        EnergyStore(tmp_path / "brief.sqlite3"),
        hw,
        hw.sample,
        now = lambda: hw.t,
        directory = lambda: people.copy(),
    )
    srv.configure(OWNER, PLAN, "UTC", 0)
    hw.step(1000)
    people["owner"] = ("alice", False)
    srv.retire_account("owner")
    people["owner"] = ("alice", True)
    hw.step(2000)
    srv.tick()
    assert not srv.active
    view = srv.view(OWNER)
    assert view["totals"]["All time"]["seconds"] == 1
    assert not view["plan"]["enabled"]
