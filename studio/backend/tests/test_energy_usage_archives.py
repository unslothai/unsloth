# SPDX-License-Identifier: AGPL-3.0-only
"""Overlapping user activity, deletion cutoffs and isolated archive faults."""

import json
from datetime import datetime, timezone

import pytest

from routes.energy import _response, archive_page
from test_energy_host import OWNER, PLAN, setup
from utils.energy_math import new_book
from utils.energy_usage import HostUsage


T = int(datetime(2026, 1, 1, 23, 59, 54, tzinfo = timezone.utc).timestamp() * 1000)


@pytest.mark.parametrize("reverse", [True, False])
def test_midnight_replay_keeps_original_priority_and_elapsed_union(tmp_path, reverse):
    hw, _, service, reopen = setup(tmp_path, T)

    def wall(ms):
        return T + ms + (1000 if ms > 4800 else 0)

    previous = 0
    for now in range(3000, 15001, 3000):
        hw.t, hw.mono = wall(now), 100 + now
        rows = []
        for start, end in ((4900, 11000), (5100, 8500)):
            if start >= now or end <= previous:
                continue
            done = end <= now
            rows.append(
                dict(
                    id = str(start),
                    account_id = "x",
                    started_at = wall(start) / 1000,
                    finished_at = wall(end) / 1000 if done else None,
                    started_monotonic = (100 + start) / 1000,
                    finished_monotonic = (100 + end) / 1000 if done else None,
                    status = "completed" if done else "running",
                    completion_tokens = 50 if done else None,
                )
            )
        if reverse:
            rows.reverse()
        hw.requests = rows
        hw.host_energy_snapshot = lambda after: dict(
            entries = hw.requests, cursor = str(hw.t), partial = False, logging_enabled = True
        )
        service.tick()
        previous = now
    for reader in (service, reopen()):
        host = reader.view(OWNER)["host"]
        assert host["rows"][0]["tokens"] == 100
        assert host["rows"][0]["seconds"] == pytest.approx(6.1)
        for day, expected in (("2026-01-01", 0.1), ("2026-01-02", 6)):
            row = reader.usage(OWNER, "custom", day, day, 1)["rows"][0]
            assert row["seconds"] == pytest.approx(expected)


def test_user_deletion_work_does_not_scale_with_completion_count():
    class CountingList(list):
        scans = 0

        def __iter__(self):
            self.scans += 1
            return super().__iter__()

    deleted = CountingList([("2026-01-01", "2026-01-01", T + 500)])
    book = dict(new_book(), _deleted = deleted, _dirty = set(), session = "test")
    host = HostUsage()
    host.cursor = "0"
    host.reset(T)
    events = [
        dict(
            id = str(i),
            account_id = "x",
            started_at = (T + i * 10) / 1000,
            finished_at = (T + i * 10 + 10) / 1000,
            status = "completed",
            completion_tokens = 1,
        )
        for i in range(200)
    ]
    feed = dict(entries = events, cursor = "1", partial = False, logging_enabled = True)
    host.observe(feed, book, dict(t = T + 3000, mono = 3000), dict(t = T, mono = 0), timezone.utc)
    pair = book["days"]["2026-01-01"]["usage"]["x"]
    assert pair == pytest.approx([150, 1.5])
    assert deleted.scans <= 3


def _seal(service):
    view = service.configure(OWNER, dict(PLAN, currency = "EUR"), "UTC", 1, archive = True)
    return view["archives"][0]


@pytest.mark.parametrize("remove", [True, False])
def test_archive_resolves_account_after_reading_rows(tmp_path, monkeypatch, remove):
    hw, people, service, _ = setup(tmp_path)
    hw.window("x", 0.75, 2, 47)
    hw.step()
    service.tick()
    key = _seal(service)["id"]
    read = service.store.archive_page

    def change(*args, **kwargs):
        if remove:
            people.pop("x")
            people["new"] = ("Alice", True)
        else:
            people["x"] = ("Renamed", True)
        return read(*args, **kwargs)

    monkeypatch.setattr(service.store, "archive_page", change)
    response = archive_page(key, access = (service, OWNER, True))
    row = json.loads(response.body)["days"][0]["rows"][0]
    assert row == dict(
        label = "" if remove else "Renamed",
        kind = "retired" if remove else "user",
        tokens = 47,
        seconds = 1.25,
    )


def test_archive_directory_read_is_owner_only_and_outside_snapshot(tmp_path, monkeypatch):
    from contextlib import contextmanager

    hw, _, service, _ = setup(tmp_path)
    hw.window("x", 0.75, 2, 47)
    hw.step()
    service.tick()
    key = _seal(service)["id"]
    calls = []
    transaction = service.store._transaction

    @contextmanager
    def track():
        with transaction() as db:
            yield db
        calls.append("closed")

    def labels():
        calls.append("labels")
        return {"x": ("Alice", True)}

    monkeypatch.setattr(service.store, "_transaction", track)
    service.directory = labels
    data = archive_page(key, access = (service, OWNER, True))
    assert json.loads(data.body)["days"][0]["rows"][0]["label"] == "Alice"
    assert calls == ["closed", "labels"]
    calls.clear()
    public = archive_page(key, access = (service, OWNER, False))
    assert "rows" not in json.loads(public.body)["days"][0]
    assert calls == ["closed"]


@pytest.mark.parametrize("raw", ['{"sum":', "[]", '{"cost":NaN}', "{}"])
def test_corrupt_summary_cannot_break_live_reads_or_committed_settings(tmp_path, raw):
    hw, _, service, reopen = setup(tmp_path)
    hw.step()
    service.tick()
    key = _seal(service)["id"]
    with service.store.batch() as conn:
        conn.execute("UPDATE energy_archives SET summary=?", (raw,))
    reader = reopen()
    archive = reader.view(OWNER)["archives"][0]
    assert archive == dict(id = key, revision = 1, source = "currency", damaged = True)
    response = _response(
        (reader, OWNER, True), "configure", dict(PLAN, currency = "EUR", extra = 30), "UTC", 2
    )
    assert response.status_code == 200 and json.loads(response.body)["revision"] == 3
    assert reopen().view(OWNER)["revision"] == 3


@pytest.mark.parametrize("raw", ["", '{"sum":'])
def test_bad_day_is_marked_in_ledger_archive_and_export_data(tmp_path, raw):
    hw, people, service, reopen = setup(tmp_path)
    hw.step()
    service.tick()
    bad = "2023-02-01"
    with service.store.batch() as conn:
        conn.execute(
            "INSERT INTO energy_days SELECT account,subject,?,? FROM energy_meters", (bad, raw)
        )
    reader = reopen()
    assert reader.view(OWNER)["health"]["damaged"] == [bad]
    archive = _seal(reader)
    assert archive["damaged"] and archive["kwh"] > 0
    key = archive["id"]
    rows = reader.store.archive_page(OWNER[0], key, None, None, 0, 10, people = people)["days"]
    assert rows[-1]["day"] == bad and rows[-1]["damaged"]
    assert not rows[0].get("damaged") and rows[0]["kwh"] > 0
    assert "_damaged" not in json.dumps(rows)
    reader.store.delete_archive(OWNER[0], key, bad, bad, 1)
    assert not reader.store.archives(OWNER[0])[0].get("damaged")


def test_malformed_sealed_day_does_not_hide_valid_neighbors(tmp_path):
    hw, _, service, _ = setup(tmp_path, T + 5000)
    hw.step()
    service.tick()
    key = _seal(service)["id"]
    with service.store.batch() as conn:
        conn.execute("UPDATE energy_archive_days SET totals='{' WHERE day='2026-01-01'")
    rows = service.store.archive_page(OWNER[0], key, None, None, 0, 10)["days"]
    assert rows[-1]["damaged"] and not rows[0].get("damaged")
    service.store.delete_archive(OWNER[0], key, "2026-01-01", "2026-01-01", 1)
    assert service.store.archives(OWNER[0])[0]["first"] == "2026-01-02"


def test_delete_preserves_malformed_neighbor_with_crossing_text(tmp_path):
    hw, _, service, _ = setup(tmp_path, T + 5000)
    hw.step()
    service.tick()
    key = _seal(service)["id"]
    raw = '{"crossing":'
    with service.store.batch() as conn:
        conn.execute("UPDATE energy_archive_days SET totals=? WHERE day='2026-01-02'", (raw,))
    service.store.delete_archive(OWNER[0], key, "2026-01-01", "2026-01-01", 1)
    assert service.store.archives(OWNER[0])[0]["damaged"]
    with service.store.batch() as conn:
        assert conn.execute("SELECT totals FROM energy_archive_days").fetchall() == [(raw,)]


@pytest.mark.parametrize(
    "column,value", [("id", "invalid"), ("revision", -1), ("source", "currency#")]
)
def test_bad_archive_identifiers_do_not_disable_the_meter(tmp_path, column, value, caplog):
    hw, _, service, reopen = setup(tmp_path)
    hw.step()
    service.tick()
    _seal(service)
    with service.store.batch() as conn:
        conn.execute(f"UPDATE energy_archives SET {column}=?", (value,))
    response = reopen().view(OWNER)
    assert not response["archives"]
    assert response["revision"] == 2
    assert "Invalid electricity archive metadata" in caplog.text
    with service.store.batch() as conn:
        assert conn.execute("SELECT COUNT(*) FROM energy_archives").fetchone()[0] == 1
