# SPDX-License-Identifier: AGPL-3.0-only
"""Regression checks for ledger compatibility, isolated edits and recovery."""

import json
import sqlite3

import pytest

from test_energy_archives import DAYS, LIVE, OLD, sample
from test_energy_host import OWNER, PLAN, setup
from utils import energy_archives as archives
from utils.energy_store import EnergyStore


def test_archived_estimates_follow_remaining_days_and_upgrade_cached_summary(tmp_path):
    store = EnergyStore(tmp_path / "meter.sqlite3")
    disk = sample()
    disk["history"]["days"][DAYS[0]]["sum"]["estimated"] = True
    with store.batch() as conn:
        archives.archive(conn, "id", disk, "currency")
        (meta,) = archives.summaries(conn, "id")
        assert meta["estimated"]
        key = meta["id"]
        conn.execute("UPDATE energy_archives SET summary=json_remove(summary,'$.estimated')")
    store.open_ledgers({})
    (meta,) = store.archives("id")
    assert meta["estimated"]
    rows = store.archive_page("id", key, None, None, 0, 10)["days"]
    assert [bool(r.get("estimated")) for r in rows] == [False, False, True]
    store.delete_archive("id", key, DAYS[0], DAYS[0], meta["revision"])
    assert not store.archives("id")[0].get("estimated")


@pytest.mark.parametrize("registered", [True, False])
def test_bad_old_plan_cannot_block_other_active_ledger(tmp_path, registered):
    store = EnergyStore(tmp_path / "meter.sqlite3")
    owner = ("owner", LIVE[1])
    people = {"id": (OLD[1], True), "owner": ("admin", True)}
    store.save(OLD, sample(), 0)
    store.save(owner, sample(), 0)
    if registered:
        store.open_ledgers(people)
        (archive,) = store.archives("id")
        store.delete_archive("id", archive["id"], DAYS[0], DAYS[-1], archive["revision"])
    with store.batch() as conn:
        conn.execute("UPDATE energy_meters SET plan='{}' WHERE account=? AND subject=?", OLD)
    assert owner in store.open_ledgers(people)
    assert store.load(owner)["plan"]["enabled"]
    assert bool(store.load(LIVE)) == registered
    assert not store.archives("id")
    with store.batch() as conn:
        assert (
            conn.execute(
                "SELECT plan FROM energy_meters WHERE account=? AND subject=?", OLD
            ).fetchone()[0]
            == "{}"
        )


def test_recovery_metadata_erased_only_in_range(tmp_path):
    store = EnergyStore(tmp_path / "meter.sqlite3")
    disk = sample()
    store.save(OLD, disk, 0)
    with store.batch() as conn:
        h = json.loads(conn.execute("SELECT history FROM energy_meters").fetchone()[0])
        h["_recovery"] = {
            "through": h["last"],
            **{k: {day: [0, 0] for day in DAYS} for k in ("days", "inputs", "gaps")},
        }
        conn.execute("UPDATE energy_meters SET history=?", (json.dumps(h),))
        archives.register_legacy(conn, OLD)
        (meta,) = archives.summaries(conn, "id")
        archives.delete(conn, "id", meta["id"], DAYS[0], DAYS[0], meta["revision"])
        r = json.loads(conn.execute("SELECT history FROM energy_meters").fetchone()[0])["_recovery"]
        for field in ("days", "inputs", "gaps"):
            assert set(r[field]) == set(DAYS[1:])


def test_estimated_groups_survive_storage_and_report_totals(tmp_path):
    store = EnergyStore(tmp_path / "meter.sqlite3")
    disk = sample()
    row = disk["history"]["days"][DAYS[2]]["sum"]
    row.update(
        genEstimated = 1,
        pricedTokens = 3,
        genSeconds = 2,
        genCost = 1,
        carriedTokens = 0,
        crossing = dict(first = DAYS[1], tokens = 3, carried = 0, cost = 1, seconds = 2, genEstimated = 1),
    )
    store.save(LIVE, disk, 0)
    current = store.load(LIVE)["history"]["days"][DAYS[2]]["sum"]
    assert current["genEstimated"] == current["crossing"]["genEstimated"] == 1
    from utils.energy_service import _add
    from utils.energy_math import empty_sum

    summary = empty_sum()
    _add(summary, current)
    _add(summary, current)
    assert summary["genEstimated"] == 2
    row["crossing"]["genEstimated"] = 2
    with pytest.raises(ValueError):
        store.save(LIVE, disk, 1)


def test_setting_edit_copies_only_modified_days_and_rolls_back(tmp_path, monkeypatch):
    hw, people, srv, reopen = setup(tmp_path)
    hw.window("x", 0, 2, 7)
    hw.step()
    srv.tick()
    meter = next(iter(srv.meters.values()))
    days = meter.disk["history"]["days"]
    today = max(days)
    days[DAYS[0]] = sample()["history"]["days"][DAYS[0]]
    before = json.dumps(days, sort_keys = True)
    hw.step()
    hw.window("y", -1, 0, 9)
    with monkeypatch.context() as patch:

        def fail(*args, **kwargs):
            raise sqlite3.OperationalError("busy")

        patch.setattr(srv.store, "save", fail)
        with pytest.raises(sqlite3.OperationalError):
            srv.configure(OWNER, PLAN, "UTC", 1)
    assert json.dumps(days, sort_keys = True) == before
    srv.configure(OWNER, PLAN, "UTC", 1)
    updated = next(iter(srv.meters.values())).disk["history"]
    assert "_sharedDays" not in updated
    assert updated["days"][DAYS[0]] is days[DAYS[0]]
    assert updated["days"][today] is not days[today]
    assert len(srv.view(OWNER)["host"]["rows"]) == 2
