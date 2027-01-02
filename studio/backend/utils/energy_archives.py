# SPDX-License-Identifier: AGPL-3.0-only
"""Account-scoped archive operations inside an EnergyStore transaction."""

from __future__ import annotations

import json
import logging
import re
import uuid

from utils.energy_math import empty_sum, erase, new_book


SCHEMA = """
CREATE TABLE IF NOT EXISTS energy_archives (
    id TEXT PRIMARY KEY, account TEXT NOT NULL, source TEXT NOT NULL,
    legacy_subject TEXT, revision INTEGER NOT NULL, summary TEXT, snapshot TEXT,
    UNIQUE (account, legacy_subject)
);
CREATE TABLE IF NOT EXISTS energy_archive_days (
    archive TEXT NOT NULL, day TEXT NOT NULL, totals TEXT NOT NULL,
    PRIMARY KEY (archive, day)
) WITHOUT ROWID;
"""
_TOTALS = ("kwh", "cost", "missing", "unpriced", "tokens")
_FIELDS = (*_TOTALS, "cpu", "gpu")
_FIRST, _LAST = "0000-01-01", "9999-12-31"


def _summary(currency, timezone, days, recovery):
    result = dict(currency = currency, timezone = timezone, label = "", estimated = False)
    result.update(dict.fromkeys(_TOTALS, 0))
    first, last = min(recovery, default = _LAST), max(recovery, default = _FIRST)
    for day, row in days:
        first, last = min(day, first), max(day, last)
        if "_damaged" in row:
            result["damaged"] = True
        result["estimated"] |= row["sum"].get("estimated") is True
        for field in _TOTALS:
            result[field] += row["sum"][field]
    if first > last:
        return None
    for missing, tokens in recovery.values():
        result["missing"] += missing
        result["tokens"] += tokens
    result.update(first = first, last = last)
    return json.dumps(result, allow_nan = False)


def refresh_estimates(db):
    """Derive the missing flag once for old summaries without rewriting day rows."""
    for key, account, subject, raw in db.execute(
        "SELECT id,account,legacy_subject,summary FROM energy_archives "
        "WHERE summary IS NOT NULL AND json_valid(summary) AND json_type(summary,'$.estimated') IS NULL"
    ).fetchall():
        if subject is None:
            query, params = "SELECT 1 FROM energy_archive_days WHERE archive=?", (key,)
        else:
            query = "SELECT 1 FROM energy_days WHERE account=? AND subject=?"
            params = (account, subject)
        found = db.execute(
            query + " AND json_valid(totals) AND json_extract(totals,'$.sum.estimated')=1 LIMIT 1",
            params,
        ).fetchone()
        data = json.loads(raw)
        if isinstance(data, dict):
            data["estimated"] = found is not None
            db.execute("UPDATE energy_archives SET summary=? WHERE id=?", (json.dumps(data), key))


class ArchiveNotFound(LookupError):
    """Only a missing archive is an HTTP 404."""


def _read_day(raw, original = None):
    """Validate settled data separately. Only live repairs carry the original bytes."""
    from utils.energy_store import _SESSION, _dict, _summary as validate_sum, _text

    row = {}
    try:
        row = _dict(json.loads(raw))
        row.pop("_details", None)
        validate_sum(row.get("sum"))
    except (ValueError, TypeError, RecursionError, OverflowError):
        # Never promote a damaged subtotal to a known zero.
        row = dict(
            sum = dict(empty_sum(), incomplete = True, partialTokens = True),
            usage = row.get("usage", {}),
            usageIncomplete = True,
            gapsTruncated = True,
        )
    else:
        try:
            _text(row.get("session"), _SESSION)
            validate_sum(row.get("run"))
            return row
        except (ValueError, TypeError, RecursionError, OverflowError):
            if "_damaged" not in row:
                row["_knownTotals"] = True
    row["_damaged"] = original().hex() if original else True
    if original:
        row.update(session = "", run = empty_sum())
    else:
        # An archive deletion must not rewrite the damaged half of a crossing.
        row.pop("run", None)
    return row


def register_legacy(db, scope):
    """Keep the original day rows, even when a pending checkpoint spans midnight."""
    from utils.energy_store import LIVE, _scope

    _scope(scope)
    account, subject = scope
    if subject == LIVE:
        raise ValueError("Cannot archive a live meter by reference")
    if db.execute(
        "SELECT 1 FROM energy_archives WHERE account=? AND legacy_subject=?", scope
    ).fetchone():
        return
    row = db.execute(
        "SELECT CAST(plan AS BLOB), timezone, history FROM energy_meters WHERE account=? AND subject=?",
        scope,
    ).fetchone()
    if row is None:
        raise LookupError("Meter unavailable")
    currency = json.loads(row[0])["currency"]
    recovery = json.loads(row[2]).get("_recovery", {}).get("days", {})
    days = db.execute(
        "SELECT day,CAST(totals AS BLOB) FROM energy_days WHERE account=? AND subject=?", scope
    )
    summary = _summary(currency, row[1], ((day, _read_day(raw)) for day, raw in days), recovery)
    # A null summary is a tombstone. Even after full deletion the same scope
    # will never be mistaken for an unregistered meter at startup.
    db.execute(
        "INSERT INTO energy_archives(id,account,source,legacy_subject,revision,summary) "
        "VALUES (?,?,'legacy',?,1,?)",
        (uuid.uuid4().hex, account, subject, summary),
    )


def archive(db, account, disk, source):
    """Seal the validated aggregates. Never persist cursors, request IDs or sensor buffers."""
    from utils.energy_store import _pack, _private_days, validate_import

    if not isinstance(account, str) or not account or source not in ("legacy", "zone", "currency"):
        raise ValueError("Invalid archive")
    data = validate_import(disk)
    days = data["history"].pop("days")
    if not days:
        return
    _private_days(disk["history"]["days"], days)
    summary = _summary(data["plan"]["currency"], data["timezone"], days.items(), {})
    key = uuid.uuid4().hex
    db.execute(
        "INSERT INTO energy_archives(id,account,source,revision,summary,snapshot) "
        "VALUES (?,?,?,1,?,?)",
        (key, account, source, summary, _pack(data)),
    )
    db.executemany(
        "INSERT INTO energy_archive_days VALUES (?,?,?)",
        ((key, day, _pack(row)) for day, row in days.items()),
    )


def _read_summary(raw):
    """Return only public, validated fields, including for archives from older builds."""
    from utils.energy_store import _boolean, _check, _day, _dict, _number, _text, _uint

    data = _dict(json.loads(raw))
    result = dict(
        currency = _text(data.get("currency"), re.compile("[A-Z]{3}"), 3),
        timezone = _text(data.get("timezone"), re.compile("[A-Za-z0-9_+./:-]+"), 128),
        label = "",
        first = _day(data.get("first")),
        last = _day(data.get("last")),
        estimated = _boolean(data.get("estimated", False)),
    )
    _check(result["first"] <= result["last"])
    for field in _TOTALS:
        result[field] = (_uint if field == "tokens" else _number)(data.get(field))
    if _boolean(data.get("damaged", False)):
        result["damaged"] = True
    return result


def summaries(db, account):
    if not isinstance(account, str) or not account:
        raise ValueError("Invalid archive account")
    result = []
    for key, revision, source, raw in db.execute(
        "SELECT id,revision,source,CAST(summary AS BLOB) FROM energy_archives "
        "WHERE account=? AND summary IS NOT NULL ORDER BY rowid DESC",
        (account,),
    ):
        # No safe route or concurrency check exists for corrupt identifiers.
        # Keep the original in SQLite and avoid poisoning every live response.
        if (
            not isinstance(key, str)
            or not re.fullmatch("[0-9a-f]{32}", key)
            or type(revision) is not int
            or not 0 <= revision <= 2**53 - 1
            or source not in ("legacy", "zone", "currency")
        ):
            logging.getLogger(__name__).warning("Invalid electricity archive metadata")
            continue
        try:
            item = _read_summary(raw)
        except (ValueError, TypeError, RecursionError, OverflowError):
            # One bad snapshot must not turn a committed settings edit into an error.
            item = dict(damaged = True)
        result.append(dict(item, id = key, revision = revision, source = source))
    return result


def _lookup(db, account, key, first, last):
    from utils.energy_store import LIVE, _day

    if first != _FIRST:
        _day(first)
    if (
        first > _day(last)
        or not isinstance(key, str)
        or not re.fullmatch("[0-9a-f]{32}", key)
        or not isinstance(account, str)
        or not account
    ):
        raise ValueError("Invalid archive or date range")
    row = db.execute(
        "SELECT revision,legacy_subject,summary,snapshot FROM energy_archives "
        "WHERE account=? AND id=? AND summary IS NOT NULL",
        (account, key),
    ).fetchone()
    if row is None or row[1] == LIVE:
        raise ArchiveNotFound("Archive unavailable")
    revision, subject, summary, snapshot = row
    if subject is not None:
        original = db.execute(
            "SELECT history FROM energy_meters WHERE account=? AND subject=?", (account, subject)
        ).fetchone()
        if original is None:
            raise ArchiveNotFound("Archive unavailable")
        disk = {"history": json.loads(original[0])}
    else:
        disk = json.loads(snapshot)
    return revision, subject, _read_summary(summary), disk


def page(
    db,
    account,
    archive_id,
    first,
    last,
    offset,
    limit,
    *,
    people = None,
    labels = None,
):
    from utils.energy_usage import public_rows
    from utils.energy_store import _recover_usage, _restore_usage, _uint

    _uint(offset)
    if not _uint(limit, 500):
        raise ValueError("Empty page")
    first = _FIRST if first is None else first
    last = _LAST if last is None else last
    revision, subject, _, disk = _lookup(db, account, archive_id, first, last)
    recovery = disk["history"].get("_recovery", {}).get("days", {})
    # Keep large user maps and diagnostic arrays out of summary pages and CSV.
    # Invalid JSON must still reach the reader as-is for damage reporting.
    projection = "totals"
    if people is None and labels is None:
        # For small days parsing twice costs more than passing a few extra bytes.
        projection = (
            "CASE WHEN length(CAST(totals AS BLOB)) <= 1024 THEN totals "
            "WHEN json_valid(totals) THEN json_remove(totals,"
            "'$.usage','$.split','$.gaps','$.interpolations') ELSE totals END"
        )
    fields = f"SELECT day,CAST({projection} AS BLOB) FROM "
    if subject is None:
        query = fields + "energy_archive_days WHERE archive=? AND day BETWEEN ? AND ?"
        params = (archive_id, first, last)
    else:
        query = fields + "energy_days WHERE account=? AND subject=? AND day BETWEEN ? AND ?"
        params = (account, subject, first, last)
        if recovery:
            # Include dates that were known only to the recovery checkpoint.
            query += (
                " UNION ALL SELECT r.key,NULL FROM json_each(?) AS r WHERE r.key BETWEEN ? AND ? "
                "AND NOT EXISTS (SELECT 1 FROM energy_days "
                "WHERE account=? AND subject=? AND day=r.key)"
            )
            params += (json.dumps(recovery), first, last, account, subject)
    count = db.execute("SELECT count(*) FROM (" + query + ")", params).fetchone()[0]
    rows = db.execute(query + " ORDER BY day DESC LIMIT ? OFFSET ?", (*params, limit, offset))
    days = []
    for day, raw in rows:
        row = _read_day(raw) if raw is not None else {}
        values = row["sum"] if row else empty_sum()
        missing, tokens = recovery.get(day, (0, 0))
        values["missing"] += missing
        values["tokens"] += tokens
        item = dict(day = day, **{key: values[key] for key in _FIELDS})
        item["estimated"] = bool(values.get("estimated"))
        if "_damaged" in row:
            item["damaged"] = True
            if row.get("_knownTotals") is True:
                item["knownTotals"] = True
        if people is not None or labels is not None:
            _restore_usage(row)
            pending = disk["history"].get("_recovery", {}).get("usage", {})
            _recover_usage(row, pending.get(day, {}) if isinstance(pending, dict) else None)
            usage = row.get("usage", {})
            if usage and labels is not None:
                labels.append((item, usage))
            elif usage:
                item["rows"] = public_rows(usage, people)
            if row.get("usageIncomplete") or row.get("split"):
                item["incomplete"] = True
        days.append(item)
    return dict(revision = revision, count = count, days = days)


def delete(db, account, archive_id, first, last, expected):
    """Remove days, crossing prices and the matching part of any interrupted checkpoint."""
    prepare_delete(db, account, archive_id, first, last, expected)(db)


def prepare_delete(db, account, archive_id, first, last, expected):
    """Read immutable closed days on a snapshot, then recheck before committing."""
    from utils.energy_store import Conflict, _pack, _uint, get_timezone

    _uint(expected)
    revision, subject, summary, disk = _lookup(db, account, archive_id, first, last)
    if revision != expected:
        raise Conflict("Archive changed")
    history = disk["history"]
    if subject is None:
        query = "SELECT day,CAST(totals AS BLOB) FROM energy_archive_days WHERE archive=?"
        params = (archive_id,)
    else:
        query = "SELECT day,CAST(totals AS BLOB) FROM energy_days WHERE account=? AND subject=?"
        params = (account, subject)
    days = history["days"] = {}
    tz = get_timezone(summary["timezone"])
    recovery = history.get("_recovery", {})
    if recovery:
        for field in ("days", "gaps", "inputs", "usage"):
            if field in recovery:
                recovery[field] = {
                    day: row for day, row in recovery[field].items() if not first <= day <= last
                }
        if not recovery["days"]:
            del history["_recovery"]
        elif "generation" in recovery:
            group = dict(recovery, last = recovery["through"], days = {})
            erase(group, first, last, tz = tz)
            for key in ("generation", "start", "end"):
                recovery[key] = group[key]

    def survivors():
        # Recompute the aggregate from retained days (avoid subtracting nearly
        # equal floating-point totals). Only crossing groups can need changes
        # outside the range. One deleted date also triggers legacy carry cleanup.
        found = False
        for day, raw in db.execute(query, params):
            if first <= day <= last:
                if not found:
                    days[day] = {}
                    found = True
                continue
            row = _read_day(raw)
            if (
                day > last
                and "run" in row
                and any(
                    isinstance(part, dict) and ("crossing" in part or "carriedTokens" in part)
                    for part in (row["sum"], row.get("run"))
                )
            ):
                days[day] = row
            yield day, row

    updated = _summary(
        summary["currency"], summary["timezone"], survivors(), recovery.get("days", {})
    )
    erase(history, first, last, tz = tz)
    changes = [(day, _pack(days[day])) for day in history["_dirty"] if day in days]
    for field in ("days", "_dirty", "_deleted", "_tail", "running", "pending"):
        history.pop(field, None)
    snapshot = _pack(disk) if subject is None else None
    legacy = _pack(history if updated else new_book()) if subject is not None else None

    def commit(connection):
        current = connection.execute(
            "SELECT revision,legacy_subject FROM energy_archives WHERE account=? AND id=? "
            "AND summary IS NOT NULL",
            (account, archive_id),
        ).fetchone()
        if current != (expected, subject):
            raise Conflict("Archive changed")
        if subject is None:
            connection.execute(
                "DELETE FROM energy_archive_days WHERE archive=? AND day BETWEEN ? AND ?",
                (*params, first, last),
            )
            connection.executemany(
                "UPDATE energy_archive_days SET totals=? WHERE archive=? AND day=?",
                ((raw, archive_id, day) for day, raw in changes),
            )
            if updated is None:
                connection.execute(
                    "DELETE FROM energy_archives WHERE account=? AND id=?", (account, archive_id)
                )
                return
        else:
            connection.execute(
                "DELETE FROM energy_days WHERE account=? AND subject=? AND day BETWEEN ? AND ?",
                (*params, first, last),
            )
            connection.executemany(
                "UPDATE energy_days SET totals=? WHERE account=? AND subject=? AND day=?",
                ((raw, account, subject, day) for day, raw in changes),
            )
            connection.execute(
                "UPDATE energy_meters SET history=? WHERE account=? AND subject=?",
                (legacy, *params),
            )
        connection.execute(
            "UPDATE energy_archives SET revision=revision+1,summary=?,snapshot=? "
            "WHERE account=? AND id=?",
            (updated, snapshot, account, archive_id),
        )

    return commit
