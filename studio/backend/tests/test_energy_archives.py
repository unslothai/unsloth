# SPDX-License-Identifier: AGPL-3.0-only
"""Read-only registration and transactional, account-scoped archive edits."""

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone

import pytest

from utils import energy_archives as archives
from utils.energy_math import empty_sum, new_book
from utils.energy_store import Conflict, EnergyStore
from test_energy_service import PLAN


DAYS = ("2026-01-01", "2026-01-02", "2026-01-03")
OLD = ("id", "old_name")
LIVE = ("id", "\x01live")


def sample():
    history = new_book()
    start = int(datetime(2026, 1, 1, 23, 59, 59, tzinfo = timezone.utc).timestamp() * 1000)
    history.update(start = start, end = start + 2000, last = start + 3000)
    history["generation"].update(tokens = 3, cost = 1)
    for i, day in enumerate(DAYS, 1):
        row = dict(empty_sum(), seconds = 1, tokens = i, cpu = i, gpu = i, kwh = 2 * i, cost = i)
        history["days"][day] = dict(sum = row, run = dict(row), session = "abc")
    return dict(plan = PLAN, timezone = "UTC", revision = 1, history = history)


@pytest.fixture()
def store(tmp_path):
    return EnergyStore(tmp_path / "archives.db")


def browse(
    db,
    uid,
    key,
    first = None,
    last = None,
    offset = 0,
    limit = 500,
):
    return archives.page(db, uid, key, first, last, offset, limit)


def test_legacy_registration_is_idempotent_and_preserves_pending_recovery(store):
    disk = sample()
    store.save(OLD, disk, 0)
    store.save(LIVE, disk, 0)
    with store.batch() as db:
        history = json.loads(
            db.execute("SELECT history FROM energy_meters WHERE subject='old_name'").fetchone()[0]
        )
        extra = "2026-01-04"
        history["_recovery"] = {
            "days": {DAYS[1]: [1, 2], extra: [3, 5]},
            "through": history["last"] + 3000,
        }
        db.execute(
            "UPDATE energy_meters SET history=? WHERE account=? AND subject=?",
            (json.dumps(history), *OLD),
        )
        with pytest.raises(ValueError):
            archives.register_legacy(db, LIVE)
        before = list(db.execute("SELECT * FROM energy_meters"))
        original = list(db.execute("SELECT * FROM energy_days"))
        archives.register_legacy(db, OLD)
        archives.register_legacy(db, OLD)
        assert before == list(db.execute("SELECT * FROM energy_meters"))
        assert original == list(db.execute("SELECT * FROM energy_days"))
        assert not db.execute("SELECT * FROM energy_archive_days").fetchall()
    with store.batch() as db:
        (meta,) = archives.summaries(db, "id")
        assert "old_name" not in str(meta)
        assert meta["source"] == "legacy" and meta["tokens"] == 13 and meta["missing"] == 4
        assert meta["first"] == DAYS[0] and meta["last"] == extra
        key = meta["id"]
        result = browse(db, "id", key, offset = 2, limit = 1)
        assert result["count"] == 4 and result["days"][0]["tokens"] == 4
        assert browse(db, "id", key)["days"][0]["missing"] == 3
        archives.delete(db, "id", key, DAYS[1], DAYS[1], meta["revision"])
        assert [row["tokens"] for row in browse(db, "id", key)["days"]] == [5, 3, 1]
    assert store.load(OLD, recover = True)["history"]["generation"]["tokens"] == 0
    assert store.load(LIVE)["history"]["days"] == disk["history"]["days"]
    with store.batch() as db:
        archives.delete(db, "id", key, "0000-01-01", "9999-12-31", meta["revision"] + 1)
        archives.register_legacy(db, OLD)
        assert not archives.summaries(db, "id")
        with pytest.raises(LookupError):
            browse(db, "id", key)
    assert not store.load(OLD, recover = True)["history"]["days"]


@pytest.mark.parametrize("source", ["legacy", "zone", "currency"])
def test_scoped_pagination_redaction_and_optimistic_conflict(store, source):
    disk = sample()
    disk["history"]["days"][DAYS[1]]["split"] = {"other": [0.1, 0.2, 0.3]}
    disk["history"]["_tail"] = {"private": "do not archive"}
    with store.batch() as db:
        archives.archive(db, "id", disk, source)
        (meta,) = archives.summaries(db, "id")
        key = meta["id"]
        assert meta["cost"] == 6 and meta["kwh"] == 12 and meta["currency"] == "RUB"
        assert not archives.summaries(db, "other")
        assert "other" not in str(meta)
        assert "private" not in db.execute("SELECT snapshot FROM energy_archives").fetchone()[0]
        assert "other" in str(list(db.execute("SELECT * FROM energy_archive_days")))
        with pytest.raises(LookupError):
            browse(db, "other", key)
        with pytest.raises(LookupError):
            archives.delete(db, "other", key, DAYS[0], DAYS[1], meta["revision"])
        first = browse(db, "id", key, DAYS[0], DAYS[1], limit = 1)
        assert first["count"] == 2 and first["days"][0]["tokens"] == 2
        assert "split" not in str(first) and "other" not in str(first)
        assert browse(db, "id", key, offset = 3)["days"] == []
        archives.delete(db, "id", key, DAYS[1], DAYS[1], meta["revision"])
        assert "other" not in str(list(db.execute("SELECT * FROM energy_archive_days")))
        with pytest.raises(Conflict):
            archives.delete(db, "id", key, DAYS[2], DAYS[2], meta["revision"])
    with store.batch() as db:
        (updated,) = archives.summaries(db, "id")
        assert updated["tokens"] == 4 and updated["revision"] == meta["revision"] + 1
        assert [r["day"] for r in browse(db, "id", key)["days"]] == [DAYS[2], DAYS[0]]
        archives.delete(db, "id", key, DAYS[0], DAYS[2], updated["revision"])
        assert not archives.summaries(db, "id")


def test_failed_delete_rolls_back_whole_range_and_checks_inputs(store):
    with store.batch() as db:
        archives.archive(db, "id", sample(), "currency")
        (meta,) = archives.summaries(db, "id")
        key = meta["id"]
        for kwargs in (
            dict(offset = -1),
            dict(offset = True),
            dict(limit = 0),
            dict(limit = 501),
            dict(first = "2026-02-29"),
            dict(first = DAYS[2], last = DAYS[1]),
        ):
            with pytest.raises(ValueError):
                browse(db, "id", key, **kwargs)
        with pytest.raises(ValueError):
            archives.delete(db, "id", key, DAYS[0], DAYS[1], True)
        with pytest.raises(ValueError):
            browse(db, "id", "x' OR 1")
    with closing(sqlite3.connect(store.path)) as conn, conn:
        conn.execute(
            "CREATE TRIGGER full BEFORE UPDATE ON energy_archives "
            "BEGIN SELECT RAISE(ABORT, 'out of space'); END"
        )
    with pytest.raises(sqlite3.IntegrityError):
        with store.batch() as db:
            archives.delete(db, "id", key, DAYS[0], DAYS[0], meta["revision"])
    with store.batch() as db:
        assert archives.summaries(db, "id") == [meta]
        assert browse(db, "id", key)["count"] == 3


@pytest.mark.parametrize("legacy", [True, False])
def test_cross_midnight_deletion_only_excludes_affected_generation_prices(store, legacy):
    disk = sample()
    row = disk["history"]["days"][DAYS[1]]
    for bucket in ("run", "sum"):
        row[bucket].update(
            pricedTokens = 2,
            genCost = 0.25,
            genSeconds = 1,
            crossing = dict(first = DAYS[0], cost = 0.25, seconds = 1, tokens = 2, carried = 0),
        )
    if legacy:
        store.save(OLD, disk, 0)
    with store.batch() as db:
        if legacy:
            archives.register_legacy(db, OLD)
        else:
            archives.archive(db, "id", disk, "currency")
        (meta,) = archives.summaries(db, "id")
        archives.delete(db, "id", meta["id"], DAYS[0], DAYS[0], meta["revision"])
        if legacy:
            query = "SELECT totals FROM energy_days WHERE day=?"
        else:
            query = "SELECT totals FROM energy_archive_days WHERE day=?"
        next_day = json.loads(db.execute(query, (DAYS[1],)).fetchone()[0])
        for bucket in ("run", "sum"):
            assert next_day[bucket]["pricedTokens"] == 0
            assert next_day[bucket]["genCost"] == 0
            assert next_day[bucket]["tokens"] == 2
            assert next_day[bucket]["cost"] == 2
        (after,) = archives.summaries(db, "id")
        assert after["cost"] == 5 and after["first"] == DAYS[1]


def test_archived_usage_is_owner_opt_in_and_resolves_current_identity(store):
    disk = sample()
    disk["history"]["days"][DAYS[0]]["usage"] = {"private-id": [2, 1]}
    disk["history"]["days"][DAYS[1]]["split"] = {"private-id": [55, 88, 0]}
    with store.batch() as db:
        archives.archive(db, "id", disk, "currency")
        (meta,) = archives.summaries(db, "id")
        args = (db, "id", meta["id"], DAYS[0], DAYS[1], 0, 100)
        regular = archives.page(*args)["days"]
        assert all("rows" not in row for row in regular)
        assert "private-id" not in str(regular)
        people = {"private-id": ("renamed", True)}
        owner = archives.page(*args, people = people)["days"]
        assert "rows" not in owner[0] and owner[0]["incomplete"]
        assert owner[1]["rows"] == [dict(kind = "user", label = "renamed", tokens = 2, seconds = 1)]
        assert "private-id" not in str(owner[1]["rows"])
        assert archives.page(*args, people = {})["days"][1]["rows"] == [
            dict(kind = "retired", label = "", tokens = 2, seconds = 1)
        ]
        with pytest.raises(LookupError):
            archives.page(db, "foreign", *args[2:], people = people)
