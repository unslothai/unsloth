# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Claw tables in studio.db: key/value state, the inbound queue, jobs and job runs."""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from contextlib import contextmanager
from typing import Any, Callable, Iterator, Optional

_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS claw_state (
        key TEXT PRIMARY KEY, value TEXT NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS claw_inbound (
        id TEXT PRIMARY KEY,
        update_key TEXT NOT NULL UNIQUE,
        bot_id INTEGER,
        chat_id INTEGER NOT NULL,
        message_id INTEGER,
        text TEXT NOT NULL DEFAULT '',
        files_json TEXT NOT NULL DEFAULT '[]',
        reply_to_json TEXT,
        sent_at INTEGER NOT NULL,
        created_at INTEGER NOT NULL,
        status TEXT NOT NULL DEFAULT 'queued',
        turn_id TEXT,
        user_message_id TEXT,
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
    # Messages for the owner not yet fully sent. A row is written in the same transaction that
    # records the answer or the finished run, and deleted in the one that settles its delivery.
    """CREATE TABLE IF NOT EXISTS claw_outbox (
        id TEXT PRIMARY KEY,
        created_at INTEGER NOT NULL,
        bot_id INTEGER,
        chat_id INTEGER NOT NULL,
        source TEXT NOT NULL,
        run_id TEXT,
        inbound_ids_json TEXT NOT NULL DEFAULT '[]',
        payload_json TEXT NOT NULL)""",
)

RUN_HISTORY_LIMIT = 50


def now_ms() -> int:
    return int(time.time() * 1000)


def _migrate(conn: sqlite3.Connection) -> None:
    columns = {row[1] for row in conn.execute("PRAGMA table_info(claw_inbound)")}
    for column, kind in (("bot_id", "INTEGER"), ("thread_id", "TEXT")):
        if column not in columns:
            conn.execute(f"ALTER TABLE claw_inbound ADD COLUMN {column} {kind}")


@contextmanager
def connect(begin: Optional[str] = None) -> Iterator[sqlite3.Connection]:
    from storage import studio_db
    conn = studio_db.get_connection()
    try:
        for statement in _SCHEMA:
            conn.execute(statement)
        _migrate(conn)
        conn.commit()
        if begin:
            conn.execute(begin)
        yield conn
        conn.commit()
    except BaseException:
        conn.rollback()
        raise
    finally:
        conn.close()


# --- key/value state ---------------------------------------------------------------------------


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


# --- inbound queue -----------------------------------------------------------------------------


def _inbound_from_row(row: sqlite3.Row) -> dict:
    return {
        "id": row["id"],
        "updateKey": row["update_key"],
        "chatId": row["chat_id"],
        "messageId": row["message_id"],
        "text": row["text"],
        "files": json.loads(row["files_json"] or "[]"),
        "replyTo": json.loads(row["reply_to_json"]) if row["reply_to_json"] else None,
        "sentAt": row["sent_at"],
        "createdAt": row["created_at"],
        "status": row["status"],
        "turnId": row["turn_id"],
        "userMessageId": row["user_message_id"],
        "threadId": row["thread_id"],
    }


def add_inbound(
    update_key: str,
    bot_id: Optional[int],
    chat_id: int,
    message_id: Optional[int],
    text: str,
    files: list[dict],
    reply_to: Optional[dict],
    sent_at: int,
) -> Optional[dict]:
    """Queue one owner message; None when this update was already queued (Telegram redelivery)."""
    inbound_id = str(uuid.uuid4())
    with connect() as conn:
        try:
            conn.execute(
                "INSERT INTO claw_inbound (id, update_key, bot_id, chat_id, message_id, text,"
                " files_json, reply_to_json, sent_at, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    inbound_id,
                    update_key,
                    bot_id,
                    chat_id,
                    message_id,
                    text,
                    json.dumps(files),
                    json.dumps(reply_to) if reply_to else None,
                    sent_at,
                    now_ms(),
                ),
            )
        except sqlite3.IntegrityError:
            return None
        row = conn.execute("SELECT * FROM claw_inbound WHERE id = ?", (inbound_id,)).fetchone()
    return _inbound_from_row(row)


def queued_inbound(bot_id: Optional[int], chat_id: int) -> list[dict]:
    """Queued messages received by this bot from this chat; another pairing's are never answered."""
    with connect() as conn:
        rows = conn.execute(
            "SELECT * FROM claw_inbound WHERE status = 'queued' AND bot_id IS ? AND chat_id = ?"
            " ORDER BY sent_at, created_at",
            (bot_id, chat_id),
        ).fetchall()
    return [_inbound_from_row(row) for row in rows]


def requeue_failed(
    bot_id: Optional[int],
    chat_id: int,
    thread_id: str,
    limit: int = 5,
) -> tuple[int, int]:
    """/retry: failed messages at the end of the current conversation go back to the queue. One
    saved in an earlier conversation, or that newer messages followed, is not answered out of
    order: it is marked skipped and counted, so the owner can send it again.
    Returns (requeued, skipped)."""
    with connect("BEGIN IMMEDIATE") as conn:
        failed = conn.execute(
            "SELECT id, (user_message_id IS NULL OR thread_id = ?) AND NOT EXISTS (SELECT 1"
            " FROM claw_inbound n WHERE n.bot_id IS f.bot_id AND n.chat_id = f.chat_id AND"
            " n.created_at > f.created_at AND n.status != 'failed') AS at_end FROM claw_inbound f"
            " WHERE status = 'failed' AND bot_id IS ? AND chat_id = ? ORDER BY created_at DESC",
            (thread_id, bot_id, chat_id),
        ).fetchall()
        retry = [row["id"] for row in failed if row["at_end"]][:limit]
        skip = [row["id"] for row in failed if row["id"] not in retry]
        conn.executemany(
            "UPDATE claw_inbound SET status = 'queued' WHERE id = ?", [(i,) for i in retry]
        )
        conn.executemany(
            "UPDATE claw_inbound SET status = 'skipped' WHERE id = ?", [(i,) for i in skip]
        )
    return len(retry), len(skip)


def mark_inbound(
    ids: list[str],
    status: str,
    turn_id: Optional[str] = None,
) -> None:
    if not ids:
        return
    with connect() as conn:
        conn.executemany(
            "UPDATE claw_inbound SET status = ?, turn_id = COALESCE(?, turn_id) WHERE id = ?",
            [(status, turn_id, inbound_id) for inbound_id in ids],
        )


def release_turn(ids: list[str], status: str) -> None:
    """End a turn that produced no answer. Only messages still running change: one already
    answered keeps its delivery in the outbox."""
    with connect() as conn:
        conn.executemany(
            "UPDATE claw_inbound SET status = ? WHERE id = ? AND status = 'running'",
            [(status, inbound_id) for inbound_id in ids],
        )


def skip_inbound(ids: list[str]) -> None:
    with connect() as conn:
        conn.executemany(
            "UPDATE claw_inbound SET status = 'skipped' WHERE id = ?", [(i,) for i in ids]
        )


def set_inbound_message(inbound_id: str, user_message_id: str, thread_id: str) -> None:
    """Where the message was saved: /retry only answers messages of the current conversation."""
    with connect() as conn:
        conn.execute(
            "UPDATE claw_inbound SET user_message_id = ?, thread_id = ? WHERE id = ?",
            (user_message_id, thread_id, inbound_id),
        )


def requeue_interrupted() -> tuple[int, int]:
    """After a restart: messages a turn had taken but not answered, and job runs that had not
    finished, go back to the queue. Answered messages wait in the outbox instead."""
    with connect() as conn:
        messages = conn.execute(
            "UPDATE claw_inbound SET status = 'queued' WHERE status = 'running'"
        ).rowcount
        runs = conn.execute(
            "UPDATE claw_job_runs SET status = 'queued' WHERE status = 'running'"
        ).rowcount
    return messages, runs


# --- outbox ------------------------------------------------------------------------------------


def _insert_outbox(conn: sqlite3.Connection, entry: dict) -> None:
    conn.execute(
        "INSERT INTO claw_outbox (id, created_at, bot_id, chat_id, source, run_id,"
        " inbound_ids_json, payload_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (
            entry["id"],
            now_ms(),
            entry["bot_id"],
            entry["chat_id"],
            entry["source"],
            entry.get("run_id"),
            json.dumps(entry.get("inbound_ids") or []),
            json.dumps(entry["payload"]),
        ),
    )


def record_answer(inbound_ids: list[str], entry: dict) -> None:
    """The answer to these messages is ready: queue it and mark them answered, together."""
    with connect() as conn:
        _insert_outbox(conn, {**entry, "inbound_ids": inbound_ids})
        conn.executemany(
            "UPDATE claw_inbound SET status = 'answered' WHERE id = ?",
            [(inbound_id,) for inbound_id in inbound_ids],
        )


def all_done(inbound_ids: list[str]) -> bool:
    with connect() as conn:
        rows = conn.execute(
            f"SELECT status FROM claw_inbound WHERE id IN ({','.join('?' * len(inbound_ids))})",
            inbound_ids,
        ).fetchall()
    return bool(rows) and all(row["status"] == "done" for row in rows)


def pending_outbox() -> list[dict]:
    with connect() as conn:
        rows = conn.execute("SELECT * FROM claw_outbox ORDER BY created_at, rowid").fetchall()
    return [
        {
            "id": row["id"],
            "botId": row["bot_id"],
            "chatId": row["chat_id"],
            "source": row["source"],
            "runId": row["run_id"],
            "inboundIds": json.loads(row["inbound_ids_json"]),
            "payload": json.loads(row["payload_json"]),
        }
        for row in rows
    ]


def outbox_count() -> int:
    with connect() as conn:
        return conn.execute("SELECT COUNT(*) FROM claw_outbox").fetchone()[0]


def save_outbox_progress(outbox_id: str, payload: dict) -> None:
    with connect() as conn:
        conn.execute(
            "UPDATE claw_outbox SET payload_json = ? WHERE id = ?", (json.dumps(payload), outbox_id)
        )


def settle_outbox(outbox_id: str, sent: bool) -> None:
    """Delivery is over: drop the row and record the result on what it answered, together.
    `sent` is False when the owner got none of it (refused whole, or meant for an earlier
    pairing): its messages are skipped, not retried, and a job run does not count it."""
    with connect() as conn:
        row = conn.execute("SELECT * FROM claw_outbox WHERE id = ?", (outbox_id,)).fetchone()
        if row is None:
            return
        conn.execute("DELETE FROM claw_outbox WHERE id = ?", (outbox_id,))
        conn.executemany(
            "UPDATE claw_inbound SET status = ? WHERE id = ?",
            [("done" if sent else "skipped", i) for i in json.loads(row["inbound_ids_json"])],
        )
        if sent and row["run_id"]:
            conn.execute("UPDATE claw_job_runs SET delivered = 1 WHERE id = ?", (row["run_id"],))


# --- jobs --------------------------------------------------------------------------------------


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
        "createdAt": row["created_at"],
        "updatedAt": row["updated_at"],
    }


def list_jobs(kind: Optional[str] = None) -> list[dict]:
    with connect() as conn:
        if kind:
            rows = conn.execute(
                "SELECT * FROM claw_jobs WHERE kind = ? ORDER BY created_at", (kind,)
            ).fetchall()
        else:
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
    enabled: bool = True,
) -> dict:
    now = now_ms()
    job_id = str(uuid.uuid4())
    with connect() as conn:
        conn.execute(
            "INSERT INTO claw_jobs (id, slug, title, kind, schedule_json, timezone, enabled, deliver,"
            " model, timeout_s, next_run_at, anchor_at, created_at, updated_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                job_id,
                slug,
                title,
                kind,
                json.dumps(schedule),
                timezone,
                1 if enabled else 0,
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
    "timezone": "timezone",
    "enabled": "enabled",
    "deliver": "deliver",
    "model": "model",
    "timeoutS": "timeout_s",
    "nextRunAt": "next_run_at",
    "anchorAt": "anchor_at",
    "consecutiveFailures": "consecutive_failures",
}


def update_job(job_id: str, **fields: Any) -> Optional[dict]:
    sets, values = [], []
    for key, value in fields.items():
        column = _JOB_COLUMNS[key]
        if key == "schedule":
            value = json.dumps(value)
        elif key == "enabled":
            value = 1 if value else 0
        sets.append(f"{column} = ?")
        values.append(value)
    sets.append("updated_at = ?")
    values.append(now_ms())
    with connect() as conn:
        conn.execute(f"UPDATE claw_jobs SET {', '.join(sets)} WHERE id = ?", (*values, job_id))
        row = conn.execute("SELECT * FROM claw_jobs WHERE id = ?", (job_id,)).fetchone()
    return _job_from_row(row) if row else None


def delete_job(job_id: str) -> bool:
    with connect() as conn:
        cur = conn.execute("DELETE FROM claw_jobs WHERE id = ?", (job_id,))
        return cur.rowcount > 0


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
    return row["due"] if row and row["due"] is not None else None


# --- job runs ----------------------------------------------------------------------------------


def _run_from_row(row: sqlite3.Row) -> dict:
    return {
        "id": row["id"],
        "jobId": row["job_id"],
        "source": row["source"],
        "status": row["status"],
        "scheduledFor": row["scheduled_for"],
        "createdAt": row["created_at"],
        "startedAt": row["started_at"],
        "finishedAt": row["finished_at"],
        "threadId": row["thread_id"],
        "outcome": row["outcome"],
        "message": row["message"],
        "delivered": bool(row["delivered"]),
        "errorCode": row["error_code"],
        "error": row["error"],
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


def start_run(run_id: str, thread_id: Optional[str]) -> None:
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
    thread_id: Optional[str] = None,
    deliver: Optional[dict] = None,
) -> None:
    """Record the run's result and, when it has a message for the owner, queue that message in
    the same transaction. `delivered` is set later, when the message is sent."""
    with connect() as conn:
        conn.execute(
            "UPDATE claw_job_runs SET status = ?, finished_at = ?, outcome = ?, message = ?,"
            " error_code = ?, error = ?, thread_id = COALESCE(?, thread_id) WHERE id = ?",
            (status, now_ms(), outcome, message, error_code, error, thread_id, run_id),
        )
        if deliver is not None:
            _insert_outbox(conn, {**deliver, "run_id": run_id})
        job = conn.execute("SELECT job_id FROM claw_job_runs WHERE id = ?", (run_id,)).fetchone()
        if job is not None:
            conn.execute(
                # The latest delivered run and any run whose message is still queued stay too: the
                # repeat check compares against them.
                "DELETE FROM claw_job_runs WHERE job_id = ? AND id NOT IN (SELECT id FROM"
                " claw_job_runs WHERE job_id = ? ORDER BY created_at DESC LIMIT ?) AND id IS NOT"
                " (SELECT id FROM claw_job_runs WHERE job_id = ? AND delivered = 1"
                " ORDER BY created_at DESC LIMIT 1) AND id NOT IN (SELECT run_id FROM claw_outbox"
                " WHERE run_id IS NOT NULL)",
                (job["job_id"], job["job_id"], RUN_HISTORY_LIMIT, job["job_id"]),
            )


def list_runs(job_id: str, limit: int = 10) -> list[dict]:
    with connect() as conn:
        rows = conn.execute(
            "SELECT * FROM claw_job_runs WHERE job_id = ? ORDER BY created_at DESC LIMIT ?",
            (job_id, limit),
        ).fetchall()
    return [_run_from_row(row) for row in rows]


def last_run(job_id: str) -> Optional[dict]:
    runs = list_runs(job_id, 1)
    return runs[0] if runs else None


def run_delivery(run_id: str) -> Optional[str]:
    """'sent', 'queued' (in the outbox) or None for a run's message."""
    with connect() as conn:
        row = conn.execute(
            "SELECT delivered, EXISTS (SELECT 1 FROM claw_outbox WHERE run_id = ?) AS queued"
            " FROM claw_job_runs WHERE id = ?",
            (run_id, run_id),
        ).fetchone()
    if row is None:
        return None
    return "sent" if row["delivered"] else ("queued" if row["queued"] else None)


def delete_run(run_id: str) -> None:
    with connect() as conn:
        conn.execute("DELETE FROM claw_job_runs WHERE id = ?", (run_id,))


def last_delivered_message(job_id: str) -> Optional[str]:
    """The job's latest message the owner got or is about to get (sent, or still queued), for
    the repeat check. A refused one never counts."""
    with connect() as conn:
        row = conn.execute(
            "SELECT message FROM claw_job_runs r WHERE job_id = ? AND (delivered = 1 OR EXISTS"
            " (SELECT 1 FROM claw_outbox o WHERE o.run_id = r.id)) ORDER BY created_at DESC"
            " LIMIT 1",
            (job_id,),
        ).fetchone()
    return row["message"] if row else None
