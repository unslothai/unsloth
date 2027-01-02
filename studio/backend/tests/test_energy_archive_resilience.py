# SPDX-License-Identifier: AGPL-3.0-only
"""Damaged checkpoints, snapshot consistency and private archive reads."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from threading import Event

import pytest

from test_energy_host import OWNER, PLAN, setup
from utils import energy_archives
from utils.energy_store import Conflict, LIVE


@pytest.mark.parametrize(
    "change",
    [
        dict(days = {"2026-12-27": [1]}),
        dict(days = {"2026-12-27": ["oops", 1]}),
        dict(days = {"2026-12-27": [-1, -1]}),
        dict(days = {"2026-12-27": [0, 2**53]}),
        dict(days = {"2026-99-99": [1, 1]}),
        dict(through = -1),
        dict(through = "oops"),
        dict(generation = {}, start = 1, end = 2),
    ],
)
def test_bad_recovery_preserves_settled_totals_and_original(tmp_path, change, caplog):
    hw, _, service, reopen = setup(tmp_path)
    hw.step()
    service.tick()
    with service.store.batch() as db:
        history = json.loads(db.execute("SELECT history FROM energy_meters").fetchone()[0])
        marker = dict(through = hw.t, days = {"2026-12-27": [1, 5]})
        marker.update(change)
        history["_recovery"] = marker
        db.execute("UPDATE energy_meters SET history=?", (json.dumps(history),))
    restarted = reopen()
    restarted.tick()
    hw.step()
    restarted.tick()
    for reader in (restarted, reopen()):
        view = reader.view(OWNER)
        assert not view["error"]
        totals = view["totals"]["All time"]
        assert (totals["seconds"], totals["missing"], totals["tokens"]) == (6, 0, 0)
        assert view["health"]["damaged"] == ["2026-12-27"]
        assert "_recovery" not in json.dumps(view)
    with service.store.batch() as db:
        row = json.loads(db.execute("SELECT totals FROM energy_days").fetchone()[0])
        assert json.loads(bytes.fromhex(row["_damaged"]))["_recovery"] == marker
    assert "recovery" in caplog.text.lower() and "oops" not in caplog.text


def test_corrupt_marker_without_a_day_survives_deferred_save(tmp_path):
    hw, _, service, _ = setup(tmp_path)
    store = service.store
    with store.batch() as db:
        history = json.loads(db.execute("SELECT history FROM energy_meters").fetchone()[0])
        history["_recovery"] = {"through": hw.t, "days": {"2026-12-27": ["private", 2]}}
        db.execute("UPDATE energy_meters SET history=?", (json.dumps(history),))
    scope = OWNER[0], LIVE
    disk = store.load(scope, recover = True)
    dirty = disk["history"].pop("_dirty")
    store.defer([(scope, disk, dirty, False)], hw.t, False)
    assert "private" not in store.pending.read_text()
    store.recover_session()
    saved = store.load(scope, recover = True)
    raw = saved["history"]["days"]["2026-12-27"]["_damaged"]
    assert json.loads(bytes.fromhex(raw))["_recovery"] == history["_recovery"]


def test_quarantine_keeps_confirmed_amounts_readable_across_rotation(tmp_path):
    hw, _, service, reopen = setup(tmp_path)
    hw.step()
    service.tick()
    marker = {"through": hw.t, "days": {"2026-12-27": [1]}}
    with service.store.batch() as db:
        history = json.loads(db.execute("SELECT history FROM energy_meters").fetchone()[0])
        history["_recovery"] = marker
        db.execute("UPDATE energy_meters SET history=?", (json.dumps(history),))
    restarted = reopen()
    restarted.tick()
    hw.step()
    restarted.tick()
    active = restarted.view(OWNER)["totals"]["All time"]
    assert active["seconds"] == 6 and active["cost"] > 0
    reader = reopen()
    assert reader.view(OWNER)["health"]["damaged"] == ["2026-12-27"]
    meta = reader.configure(OWNER, dict(PLAN, currency = "EUR"), "UTC", 1, archive = True)["archives"][
        0
    ]
    assert meta["damaged"] and meta["cost"] == active["cost"]
    for service in (reader, reopen()):
        page = service.store.archive_page(OWNER[0], meta["id"], None, None, 0, 10)
        day = page["days"][0]
        assert day["damaged"] and day.get("knownTotals") is True
        assert all(day[key] == active[key] for key in ("cost", "cpu", "gpu", "kwh", "tokens"))
        assert "_recovery" not in json.dumps(page)
    with reader.store.batch() as db:
        sealed = json.loads(db.execute("SELECT totals FROM energy_archive_days").fetchone()[0])
    assert json.loads(bytes.fromhex(sealed["_damaged"]))["_recovery"] == marker


@pytest.mark.parametrize("bad_usage", [False, True])
def test_rotation_keeps_verified_activity_after_session_damage(tmp_path, bad_usage):
    hw, people, service, reopen = setup(tmp_path)
    hw.window("x", 1, 2, 100)
    hw.step()
    service.tick()
    with service.store.batch() as db:
        row = json.loads(db.execute("SELECT totals FROM energy_days").fetchone()[0])
        row["session"] = None
        if bad_usage:
            row["usage"]["y"] = [-1, 2]
        db.execute("UPDATE energy_days SET totals=?", (json.dumps(row),))

    rotated = reopen().configure(OWNER, dict(PLAN, currency = "EUR"), "UTC", 1, archive = True)
    args = (OWNER[0], rotated["archives"][0]["id"], None, None, 0, 100)
    store = reopen().store
    summary = store.archive_page(*args)["days"][0]
    assert summary["damaged"] and summary["knownTotals"] and "rows" not in summary
    detail = store.archive_page(*args, people = lambda: people)["days"][0]
    assert detail["damaged"] and detail["knownTotals"]
    assert detail["rows"] == [dict(kind = "user", label = "Alice", tokens = 100, seconds = 1)]
    assert detail.get("incomplete", False) is bad_usage
    assert "_damaged" not in detail and "usage" not in detail


def _sealed(tmp_path):
    t = int(datetime(2026, 1, 1, 23, 59, 59, tzinfo = timezone.utc).timestamp() * 1000)
    hw, _, service, _ = setup(tmp_path, start = t)
    hw.window("owner", 0.25, 2.1, 35)
    hw.complete(OWNER, "cross", 0.25, 2.1, 35)
    hw.step()
    service.tick()
    meta = service.configure(OWNER, dict(PLAN, currency = "EUR"), "UTC", 1, archive = True)["archives"][
        0
    ]
    return hw, service, meta["id"]


@pytest.mark.parametrize("truncated", [False, True])
def test_bad_crossing_does_not_prevent_deleting_a_neighbor(tmp_path, truncated):
    _, service, key = _sealed(tmp_path)
    with service.store.batch() as db:
        row = json.loads(
            db.execute("SELECT totals FROM energy_archive_days WHERE day='2026-01-02'").fetchone()[
                0
            ]
        )
        assert "crossing" in row["sum"]
        if truncated:
            row.pop("run")
        else:
            row["run"]["crossing"] = {"first": "2026-01-01"}
        raw = json.dumps(row)
        db.execute("UPDATE energy_archive_days SET totals=? WHERE day='2026-01-02'", (raw,))
    rows = service.store.archive_page(OWNER[0], key, None, None, 0, 10)["days"]
    assert rows[0].get("damaged") and not rows[1].get("damaged")
    assert rows[0].get("knownTotals") is True and rows[0]["cost"] == row["sum"]["cost"]
    assert "knownTotals" not in rows[1]
    response = service.delete_archive(OWNER, key, "2026-01-01", "2026-01-01", 1)
    assert response["archives"][0]["damaged"]
    with service.store.batch() as db:
        assert db.execute("SELECT totals FROM energy_archive_days").fetchall() == [(raw,)]


@pytest.mark.parametrize("kind", ["sum", "unknown", "both"])
def test_unreadable_or_unknown_totals_stay_unavailable(tmp_path, kind):
    _, service, key = _sealed(tmp_path)
    with service.store.batch() as db:
        row = json.loads(
            db.execute("SELECT totals FROM energy_archive_days WHERE day='2026-01-02'").fetchone()[
                0
            ]
        )
        if kind == "sum":
            row["_knownTotals"] = True
            row.pop("sum")
        else:
            row["_damaged"] = "00"
            if kind == "both":
                row.pop("run")
        db.execute(
            "UPDATE energy_archive_days SET totals=? WHERE day='2026-01-02'", (json.dumps(row),)
        )
    days = service.store.archive_page(OWNER[0], key, None, None, 0, 10)["days"]
    assert days[0]["damaged"] and "knownTotals" not in days[0]


def test_archived_delete_yields_to_sampler_and_rechecks_revision(tmp_path, monkeypatch):
    hw, service, key = _sealed(tmp_path)
    hw.step()
    entered, resume = Event(), Event()
    read_day = energy_archives._read_day

    def blocking(raw):
        if not entered.is_set():
            entered.set()
            assert resume.wait(10)
        return read_day(raw)

    monkeypatch.setattr(energy_archives, "_read_day", blocking)
    with ThreadPoolExecutor(2) as pool:
        deletion = pool.submit(service.delete_archive, OWNER, key, "2026-01-01", "2026-01-01", 1)
        try:
            assert entered.wait(5)
            pool.submit(service.tick).result(timeout = 3)
            assert service.view(OWNER)["totals"]["All time"]["seconds"] == 3
            service.delete_archive(OWNER, key, "2026-01-02", "2026-01-02", 1)
        finally:
            resume.set()
        with pytest.raises(Conflict):
            deletion.result(timeout = 3)
    current = service.view(OWNER)["archives"][0]
    assert current["revision"] == 2 and current["last"] == "2026-01-01"


def test_summary_skips_large_private_payload_but_preserves_bad_rows(tmp_path, monkeypatch):
    _, service, key = _sealed(tmp_path)
    with service.store.batch() as db:
        db.execute("UPDATE energy_archive_days SET totals='broken' WHERE day='2026-01-01'")
        db.execute(
            "UPDATE energy_archive_days SET totals=json_set(totals,'$.usage',json(?)) "
            "WHERE day='2026-01-02'",
            (json.dumps({"u" + str(i): [10, 2] for i in range(500)}),),
        )
    raw_sizes = []
    parse = json.loads

    def counted(value, *args, **kwargs):
        raw_sizes.append(len(value))
        return parse(value, *args, **kwargs)

    monkeypatch.setattr(energy_archives.json, "loads", counted)
    args = (OWNER[0], key, None, None, 0, 100)
    summary = service.store.archive_page(*args)
    assert summary["days"][1]["damaged"]
    assert max(raw_sizes) < 5000
    details = service.store.archive_page(*args, people = {})
    assert details["days"][0]["rows"][0]["tokens"] == 5000
    assert summary["days"][0]["cost"] == details["days"][0]["cost"]
