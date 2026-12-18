# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Claw tables in studio.db: key/value state, the inbound queue, the outbox, jobs and job runs."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Callable, Iterator, Optional
from zoneinfo import ZoneInfo

_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS claw_state (
        key TEXT PRIMARY KEY, value TEXT NOT NULL)""",
    # Owner messages from every channel. status: queued -> running -> done | failed. thread_id is
    # the conversation the message was sent in. bot_id, chat_id and message_id are Telegram's.
    """CREATE TABLE IF NOT EXISTS claw_inbound (
        id TEXT PRIMARY KEY,
        update_key TEXT NOT NULL UNIQUE,
        channel TEXT NOT NULL,
        bot_id INTEGER,
        chat_id INTEGER,
        message_id INTEGER,
        text TEXT NOT NULL DEFAULT '',
        files_json TEXT NOT NULL DEFAULT '[]',
        reply_to_json TEXT,
        sent_at INTEGER NOT NULL,
        created_at INTEGER NOT NULL,
        status TEXT NOT NULL DEFAULT 'queued',
        thread_id TEXT)""",
    """CREATE INDEX IF NOT EXISTS claw_inbound_status ON claw_inbound(status, created_at)""",
    """CREATE TABLE IF NOT EXISTS claw_jobs (
        id TEXT PRIMARY KEY,
        slug TEXT NOT NULL UNIQUE,
        title TEXT NOT NULL,
        kind TEXT NOT NULL DEFAULT 'job',
        schedule_json TEXT NOT NULL,
        timezone TEXT NOT NULL,
        enabled INTEGER NOT NULL DEFAULT 1,
        deliver TEXT NOT NULL DEFAULT 'on_finding',
        model TEXT,
        timeout_s INTEGER NOT NULL DEFAULT 900,
        next_run_at INTEGER,
        anchor_at INTEGER,
        consecutive_failures INTEGER NOT NULL DEFAULT 0,
        created_at INTEGER NOT NULL,
        updated_at INTEGER NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS claw_job_runs (
        id TEXT PRIMARY KEY,
        job_id TEXT NOT NULL REFERENCES claw_jobs(id) ON DELETE CASCADE,
        source TEXT NOT NULL,
        status TEXT NOT NULL,
        scheduled_for INTEGER,
        created_at INTEGER NOT NULL,
        started_at INTEGER,
        finished_at INTEGER,
        thread_id TEXT,
        outcome TEXT,
        message TEXT,
        delivered INTEGER NOT NULL DEFAULT 0,
        error_code TEXT,
        error TEXT)""",
    """CREATE INDEX IF NOT EXISTS claw_job_runs_job ON claw_job_runs(job_id, created_at)""",
    # Messages for the owner not yet sent, per push channel: written in the transaction that
    # records the answer or the finished run, deleted once sent. payload_json is
    # {"steps": [...], "sent": n}. bot_id and chat_id are the Telegram binding it was written for.
    """CREATE TABLE IF NOT EXISTS claw_outbox (
        id TEXT PRIMARY KEY,
        created_at INTEGER NOT NULL,
        channel TEXT NOT NULL,
        bot_id INTEGER,
        chat_id INTEGER,
        source TEXT NOT NULL,
        run_id TEXT,
        payload_json TEXT NOT NULL)""",
)

RUN_HISTORY_LIMIT = 50

_schema_lock = threading.Lock()
_schema_ready: set[str] = set()


def now_ms() -> int:
    return int(time.time() * 1000)


def local_time(ms: int, tz: str) -> datetime:
    """Epoch `ms` in time zone `tz`, or in UTC when `tz` is unknown."""
    try:
        zone = ZoneInfo(tz)
    except Exception:
        zone = ZoneInfo("UTC")
    return datetime.fromtimestamp(ms / 1000, tz = timezone.utc).astimezone(zone)


@contextmanager
def connect(begin: Optional[str] = None) -> Iterator[sqlite3.Connection]:
    from storage import studio_db
    with studio_db.connection() as conn:
        # Once per database file, as studio_db does for its own tables.
        key = str(studio_db.studio_db_path())
        if key not in _schema_ready:
            with _schema_lock:
                for statement in _SCHEMA:
                    conn.execute(statement)
                conn.commit()
                _schema_ready.add(key)
        if begin:
            conn.execute(begin)
        yield conn


def get_state(key: str, default: Any = None) -> Any:
    with connect() as conn:
        row = conn.execute("SELECT value FROM claw_state WHERE key = ?", (key,)).fetchone()
    if row is None:
        return default
    try:
        return json.loads(row["value"])
    except ValueError:
        return default


def set_state(key: str, value: Any) -> None:
    with connect() as conn:
        conn.execute(
            "INSERT INTO claw_state (key, value) VALUES (?, ?)"
            " ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, json.dumps(value)),
        )


def delete_state(key: str) -> None:
    with connect() as conn:
        conn.execute("DELETE FROM claw_state WHERE key = ?", (key,))


def _inbound_from_row(row: sqlite3.Row) -> dict:
    return {
        "id": row["id"],
        "key": row["update_key"],
        "channel": row["channel"],
        "chatId": row["chat_id"],
        "messageId": row["message_id"],
        "text": row["text"],
        "files": json.loads(row["files_json"] or "[]"),
        "replyTo": json.loads(row["reply_to_json"]) if row["reply_to_json"] else None,
        "sentAt": row["sent_at"],
        "createdAt": row["created_at"],
        "status": row["status"],
        "threadId": row["thread_id"],
    }


# A Telegram binding: (bot id, owner chat id). Rows Telegram queued for another binding (an
# earlier pairing, another bot) are never answered and their replies never sent.
Binding = Optional[tuple[Optional[int], int]]


def _owned(binding: Binding) -> tuple[str, tuple]:
    """SQL condition (and its arguments) for rows of the Studio channel or this Telegram binding."""
    if binding is None:
        return "channel = 'studio'", ()
    return (
        "(channel = 'studio' OR (channel = 'telegram' AND bot_id IS ? AND chat_id = ?))",
        tuple(binding),
    )


def add_inbound(
    channel: str,
    update_key: str,
    text: str,
    files: list[dict],
    *,
    sent_at: int,
    thread_id: Optional[str] = None,
    reply_to: Optional[dict] = None,
    bot_id: Optional[int] = None,
    chat_id: Optional[int] = None,
    message_id: Optional[int] = None,
) -> Optional[dict]:
    """Queue one owner message; None when this key was already queued (a Telegram redelivery, a
    window retry)."""
    inbound_id = str(uuid.uuid4())
    with connect() as conn:
        try:
            conn.execute(
                "INSERT INTO claw_inbound (id, update_key, channel, bot_id, chat_id, message_id,"
                " text, files_json, reply_to_json, sent_at, created_at, thread_id)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    inbound_id,
                    update_key,
                    channel,
                    bot_id,
                    chat_id,
                    message_id,
                    text,
                    json.dumps(files),
                    json.dumps(reply_to) if reply_to else None,
                    sent_at,
                    now_ms(),
                    thread_id,
                ),
            )
        except sqlite3.IntegrityError:
            return None
        row = conn.execute("SELECT * FROM claw_inbound WHERE id = ?", (inbound_id,)).fetchone()
    return _inbound_from_row(row)


def inbound_by_key(update_key: str) -> Optional[dict]:
    with connect() as conn:
        row = conn.execute(
            "SELECT * FROM claw_inbound WHERE update_key = ?", (update_key,)
        ).fetchone()
    return _inbound_from_row(row) if row else None


def queued_inbound(binding: Binding) -> list[dict]:
    """Queued messages to answer, in the order they reached the claw."""
    where, args = _owned(binding)
    with connect() as conn:
        rows = conn.execute(
            f"SELECT * FROM claw_inbound WHERE status = 'queued' AND {where}"
            " ORDER BY created_at, rowid",
            args,
        ).fetchall()
    return [_inbound_from_row(row) for row in rows]


def remove_queued(inbound_id: str) -> str:
    """Withdraw a message, from either channel, that is still waiting: "removed"; "started" when a
    turn already took it, "unknown" otherwise. The row stays (status "removed") so a Telegram
    update delivered again is still known and not answered after all."""
    with connect() as conn:
        if conn.execute(
            "UPDATE claw_inbound SET status = 'removed' WHERE id = ? AND status = 'queued'",
            (inbound_id,),
        ).rowcount:
            return "removed"
        row = conn.execute("SELECT status FROM claw_inbound WHERE id = ?", (inbound_id,)).fetchone()
    return "unknown" if row is None or row["status"] == "removed" else "started"


def thread_busy(thread_id: str, binding: Binding) -> bool:
    """A message in this conversation is still waiting or being answered."""
    where, args = _owned(binding)
    with connect() as conn:
        return (
            conn.execute(
                "SELECT 1 FROM claw_inbound WHERE status IN ('queued', 'running')"
                f" AND thread_id = ? AND {where} LIMIT 1",
                (thread_id, *args),
            ).fetchone()
            is not None
        )


def mark_inbound(ids: list[str], status: str) -> None:
    with connect() as conn:
        conn.executemany(
            "UPDATE claw_inbound SET status = ? WHERE id = ?", [(status, i) for i in ids]
        )


def claim_inbound(ids: list[str]) -> list[str]:
    """Take waiting messages for a turn: only those still queued, so a withdrawal that came first
    wins. The ids taken, in the given order."""
    with connect() as conn:
        return [
            i
            for i in ids
            if conn.execute(
                "UPDATE claw_inbound SET status = 'running' WHERE id = ? AND status = 'queued'",
                (i,),
            ).rowcount
        ]


def requeue_running() -> int:
    """At start-up nothing runs yet: a message a turn had taken but not answered is answered now."""
    with connect() as conn:
        return conn.execute(
            "UPDATE claw_inbound SET status = 'queued' WHERE status = 'running'"
        ).rowcount


def requeue_failed(thread_id: str, binding: Binding) -> int:
    """/retry: the failed messages at the end of the conversation go back to the queue. One that
    newer messages followed stays failed: answering it now would answer the newer ones again."""
    where, args = _owned(binding)
    with connect() as conn:
        return conn.execute(
            f"UPDATE claw_inbound SET status = 'queued' WHERE status = 'failed' AND {where}"
            " AND thread_id IS ? AND created_at > (SELECT COALESCE(MAX(created_at), 0) FROM"
            f" claw_inbound WHERE {where} AND status NOT IN ('failed', 'removed'))",
            (*args, thread_id, *args),
        ).rowcount


def record_answer(inbound_ids: list[str], entries: list[dict]) -> None:
    """The answer to these messages is ready: queue it for each push channel that should get it
    and mark them done, together."""
    with connect() as conn:
        for entry in entries:
            _insert_outbox(conn, entry)
        conn.executemany(
            "UPDATE claw_inbound SET status = 'done' WHERE id = ?", [(i,) for i in inbound_ids]
        )


def _insert_outbox(conn: sqlite3.Connection, entry: dict) -> None:
    conn.execute(
        "INSERT INTO claw_outbox (id, created_at, channel, bot_id, chat_id, source, run_id,"
        " payload_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (
            str(uuid.uuid4()),
            now_ms(),
            entry["channel"],
            entry.get("bot_id"),
            entry.get("chat_id"),
            entry["source"],
            entry.get("run_id"),
            json.dumps({"steps": entry["steps"], "sent": 0}),
        ),
    )


def queue_outbox(entry: dict) -> None:
    with connect() as conn:
        _insert_outbox(conn, entry)


def pending_outbox(channel: Optional[str] = None) -> list[dict]:
    with connect() as conn:
        if channel is None:
            rows = conn.execute("SELECT * FROM claw_outbox ORDER BY created_at, rowid").fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM claw_outbox WHERE channel = ? ORDER BY created_at, rowid",
                (channel,),
            ).fetchall()
    out = []
    for row in rows:
        payload = json.loads(row["payload_json"])
        out.append(
            {
                "id": row["id"],
                "channel": row["channel"],
                "botId": row["bot_id"],
                "chatId": row["chat_id"],
                "source": row["source"],
                "steps": payload.get("steps") or [],
                "sent": int(payload.get("sent") or 0),
            }
        )
    return out


def outbox_count(channel: Optional[str] = None) -> int:
    with connect() as conn:
        if channel is None:
            return conn.execute("SELECT COUNT(*) FROM claw_outbox").fetchone()[0]
        return conn.execute(
            "SELECT COUNT(*) FROM claw_outbox WHERE channel = ?", (channel,)
        ).fetchone()[0]


def outbox_progress(outbox_id: str, steps: list[dict], sent: int) -> None:
    with connect() as conn:
        conn.execute(
            "UPDATE claw_outbox SET payload_json = ? WHERE id = ?",
            (json.dumps({"steps": steps, "sent": sent}), outbox_id),
        )


def outbox_done(outbox_id: str) -> None:
    with connect() as conn:
        conn.execute("DELETE FROM claw_outbox WHERE id = ?", (outbox_id,))


def _job_from_row(row: sqlite3.Row) -> dict:
    return {
        "id": row["id"],
        "slug": row["slug"],
        "title": row["title"],
        "kind": row["kind"],
        "schedule": json.loads(row["schedule_json"]),
        "timezone": row["timezone"],
        "enabled": bool(row["enabled"]),
        "deliver": row["deliver"],
        "model": row["model"],
        "timeoutS": row["timeout_s"],
        "nextRunAt": row["next_run_at"],
        "anchorAt": row["anchor_at"],
        "consecutiveFailures": row["consecutive_failures"],
    }


def list_jobs() -> list[dict]:
    with connect() as conn:
        rows = conn.execute("SELECT * FROM claw_jobs ORDER BY created_at").fetchall()
    return [_job_from_row(row) for row in rows]


def get_job(slug: str) -> Optional[dict]:
    with connect() as conn:
        row = conn.execute("SELECT * FROM claw_jobs WHERE slug = ?", (slug,)).fetchone()
    return _job_from_row(row) if row else None


def get_job_by_id(job_id: str) -> Optional[dict]:
    with connect() as conn:
        row = conn.execute("SELECT * FROM claw_jobs WHERE id = ?", (job_id,)).fetchone()
    return _job_from_row(row) if row else None


def create_job(
    slug: str,
    title: str,
    schedule: dict,
    timezone: str,
    deliver: str,
    next_run_at: Optional[int],
    *,
    kind: str = "job",
    model: Optional[str] = None,
    timeout_s: int = 900,
) -> dict:
    now = now_ms()
    job_id = str(uuid.uuid4())
    with connect() as conn:
        conn.execute(
            "INSERT INTO claw_jobs (id, slug, title, kind, schedule_json, timezone, deliver, model,"
            " timeout_s, next_run_at, anchor_at, created_at, updated_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                job_id,
                slug,
                title,
                kind,
                json.dumps(schedule),
                timezone,
                deliver,
                model,
                timeout_s,
                next_run_at,
                next_run_at,
                now,
                now,
            ),
        )
        row = conn.execute("SELECT * FROM claw_jobs WHERE id = ?", (job_id,)).fetchone()
    return _job_from_row(row)


_JOB_COLUMNS = {
    "title": "title",
    "schedule": "schedule_json",
    "enabled": "enabled",
    "deliver": "deliver",
    "nextRunAt": "next_run_at",
    "anchorAt": "anchor_at",
    "consecutiveFailures": "consecutive_failures",
    "timeoutS": "timeout_s",
}


def update_job(job_id: str, **fields: Any) -> Optional[dict]:
    sets, values = [], []
    for key, value in fields.items():
        if key == "schedule":
            value = json.dumps(value)
        elif key == "enabled":
            value = 1 if value else 0
        sets.append(f"{_JOB_COLUMNS[key]} = ?")
        values.append(value)
    sets.append("updated_at = ?")
    values.append(now_ms())
    with connect() as conn:
        conn.execute(f"UPDATE claw_jobs SET {', '.join(sets)} WHERE id = ?", (*values, job_id))
        row = conn.execute("SELECT * FROM claw_jobs WHERE id = ?", (job_id,)).fetchone()
    return _job_from_row(row) if row else None


def delete_job(job_id: str) -> None:
    with connect() as conn:
        conn.execute("DELETE FROM claw_jobs WHERE id = ?", (job_id,))


def claim_due_runs(now: int, following: Callable[[dict], Optional[int]]) -> int:
    """Queue a run for every due job and move its schedule on, in one transaction: a restart
    can never advance a schedule without leaving the run it owes."""
    with connect("BEGIN IMMEDIATE") as conn:
        rows = conn.execute(
            "SELECT * FROM claw_jobs WHERE enabled = 1 AND next_run_at IS NOT NULL"
            " AND next_run_at <= ? AND NOT EXISTS (SELECT 1 FROM claw_job_runs r"
            " WHERE r.job_id = claw_jobs.id AND r.status IN ('queued', 'running'))"
            " ORDER BY next_run_at",
            (now,),
        ).fetchall()
        for row in rows:
            job = _job_from_row(row)
            conn.execute(
                "INSERT INTO claw_job_runs (id, job_id, source, status, scheduled_for, created_at)"
                " VALUES (?, ?, 'schedule', 'queued', ?, ?)",
                (str(uuid.uuid4()), job["id"], job["nextRunAt"], now_ms()),
            )
            conn.execute(
                "UPDATE claw_jobs SET next_run_at = ?, updated_at = ? WHERE id = ?",
                (following(job), now_ms(), job["id"]),
            )
    return len(rows)


def next_due_at() -> Optional[int]:
    with connect() as conn:
        row = conn.execute(
            "SELECT MIN(next_run_at) AS due FROM claw_jobs WHERE enabled = 1"
            " AND next_run_at IS NOT NULL"
        ).fetchone()
    return row["due"] if row else None


def _run_from_row(row: sqlite3.Row) -> dict:
    return {
        "id": row["id"],
        "jobId": row["job_id"],
        "source": row["source"],
        "status": row["status"],
        "createdAt": row["created_at"],
        "startedAt": row["started_at"],
        "finishedAt": row["finished_at"],
        "outcome": row["outcome"],
        "message": row["message"],
        "delivered": bool(row["delivered"]),
        "errorCode": row["error_code"],
        "error": row["error"],
        "threadId": row["thread_id"],
        "scheduledFor": row["scheduled_for"],
    }


def request_run(job_id: str) -> Optional[dict]:
    """Queue a manual run; None when the job already has one queued or running."""
    with connect("BEGIN IMMEDIATE") as conn:
        busy = conn.execute(
            "SELECT 1 FROM claw_job_runs WHERE job_id = ? AND status IN ('queued', 'running')",
            (job_id,),
        ).fetchone()
        if busy:
            return None
        run_id = str(uuid.uuid4())
        conn.execute(
            "INSERT INTO claw_job_runs (id, job_id, source, status, created_at)"
            " VALUES (?, ?, 'manual', 'queued', ?)",
            (run_id, job_id, now_ms()),
        )
        row = conn.execute("SELECT * FROM claw_job_runs WHERE id = ?", (run_id,)).fetchone()
    return _run_from_row(row)


def queued_runs() -> list[dict]:
    with connect() as conn:
        rows = conn.execute(
            "SELECT * FROM claw_job_runs WHERE status = 'queued' ORDER BY created_at"
        ).fetchall()
    return [_run_from_row(row) for row in rows]


def requeue_running_runs() -> int:
    """At start-up nothing runs yet: a run cut short by a stop or a crash runs again."""
    with connect() as conn:
        return conn.execute(
            "UPDATE claw_job_runs SET status = 'queued' WHERE status = 'running'"
        ).rowcount


def start_run(run_id: str, thread_id: str) -> None:
    with connect() as conn:
        conn.execute(
            "UPDATE claw_job_runs SET status = 'running', started_at = ?, thread_id = ? WHERE id = ?",
            (now_ms(), thread_id, run_id),
        )


def finish_run(
    run_id: str,
    status: str,
    *,
    outcome: Optional[str] = None,
    message: Optional[str] = None,
    error_code: Optional[str] = None,
    error: Optional[str] = None,
    deliver: tuple[dict, ...] = (),
    delivered: bool = False,
) -> None:
    """Record the run's result and, when it has a message for the owner, queue it for each push
    channel in `deliver` in the same transaction; `delivered` records that the owner got it (in
    the conversation, if no push channel took it). Old runs past the history limit are dropped,
    except the latest delivered one, which the repeat check compares against."""
    with connect() as conn:
        conn.execute(
            "UPDATE claw_job_runs SET status = ?, finished_at = ?, outcome = ?, message = ?,"
            " error_code = ?, error = ?, delivered = ? WHERE id = ?",
            (
                status,
                now_ms(),
                outcome,
                message,
                error_code,
                error,
                int(delivered or bool(deliver)),
                run_id,
            ),
        )
        for entry in deliver:
            _insert_outbox(conn, {**entry, "run_id": run_id})
        job = conn.execute("SELECT job_id FROM claw_job_runs WHERE id = ?", (run_id,)).fetchone()
        if job is not None:
            conn.execute(
                "DELETE FROM claw_job_runs WHERE job_id = ? AND id NOT IN (SELECT id FROM"
                " claw_job_runs WHERE job_id = ? ORDER BY created_at DESC LIMIT ?) AND id IS NOT"
                " (SELECT id FROM claw_job_runs WHERE job_id = ? AND delivered = 1"
                " ORDER BY created_at DESC LIMIT 1)",
                (job["job_id"], job["job_id"], RUN_HISTORY_LIMIT, job["job_id"]),
            )


def delete_run(run_id: str) -> None:
    with connect() as conn:
        conn.execute("DELETE FROM claw_job_runs WHERE id = ?", (run_id,))


def recent_runs(job_id: str, limit: int = 10) -> list[dict]:
    with connect() as conn:
        rows = conn.execute(
            "SELECT * FROM claw_job_runs WHERE job_id = ? ORDER BY created_at DESC LIMIT ?",
            (job_id, limit),
        ).fetchall()
    return [_run_from_row(row) for row in rows]


def last_delivered_message(job_id: str) -> Optional[str]:
    """The job's latest message queued for the owner, for the repeat check."""
    with connect() as conn:
        row = conn.execute(
            "SELECT message FROM claw_job_runs WHERE job_id = ? AND delivered = 1"
            " ORDER BY created_at DESC LIMIT 1",
            (job_id,),
        ).fetchone()
    return row["message"] if row else None
