# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Claw tables in studio.db: key/value state, the inbound queue, jobs and job runs."""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from contextlib import contextmanager
from typing import Any, Iterator, Optional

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
        user_message_id TEXT)""",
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
        last_delivered TEXT,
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
)

RUN_HISTORY_LIMIT = 50


def now_ms() -> int:
    return int(time.time() * 1000)


def _migrate(conn: sqlite3.Connection) -> None:
    columns = {row[1] for row in conn.execute("PRAGMA table_info(claw_inbound)")}
    if "bot_id" not in columns:
        conn.execute("ALTER TABLE claw_inbound ADD COLUMN bot_id INTEGER")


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
    limit: int = 5,
) -> int:
    """/retry: the latest failed messages of this pairing go back to the queue for a new answer."""
    with connect() as conn:
        rows = conn.execute(
            "SELECT id FROM claw_inbound WHERE status = 'failed' AND bot_id IS ? AND chat_id = ?"
            " ORDER BY created_at DESC LIMIT ?",
            (bot_id, chat_id, limit),
        ).fetchall()
        # A new answer, not the old one again: forget the turn that failed to deliver.
        conn.executemany(
            "UPDATE claw_inbound SET status = 'queued', turn_id = NULL WHERE id = ?",
            [(row["id"],) for row in rows],
        )
    return len(rows)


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


def set_inbound_message(inbound_id: str, user_message_id: str) -> None:
    with connect() as conn:
        conn.execute(
            "UPDATE claw_inbound SET user_message_id = ? WHERE id = ?",
            (user_message_id, inbound_id),
        )


def requeue_running_inbound() -> int:
    """After a restart, messages a turn had taken but never answered go back to the queue."""
    with connect() as conn:
        cur = conn.execute("UPDATE claw_inbound SET status = 'queued' WHERE status = 'running'")
        return cur.rowcount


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
        "lastDelivered": row["last_delivered"],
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
    "lastDelivered": "last_delivered",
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


def due_jobs(now: int) -> list[dict]:
    with connect() as conn:
        rows = conn.execute(
            "SELECT * FROM claw_jobs WHERE enabled = 1 AND next_run_at IS NOT NULL"
            " AND next_run_at <= ? AND NOT EXISTS (SELECT 1 FROM claw_job_runs r"
            " WHERE r.job_id = claw_jobs.id AND r.status IN ('queued', 'running'))"
            " ORDER BY next_run_at",
            (now,),
        ).fetchall()
    return [_job_from_row(row) for row in rows]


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


def create_run(job_id: str, source: str, scheduled_for: Optional[int], status: str) -> dict:
    run_id = str(uuid.uuid4())
    now = now_ms()
    with connect() as conn:
        conn.execute(
            "INSERT INTO claw_job_runs (id, job_id, source, status, scheduled_for, created_at,"
            " started_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                run_id,
                job_id,
                source,
                status,
                scheduled_for,
                now,
                now if status == "running" else None,
            ),
        )
        row = conn.execute("SELECT * FROM claw_job_runs WHERE id = ?", (run_id,)).fetchone()
    return _run_from_row(row)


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
    delivered: bool = False,
    error_code: Optional[str] = None,
    error: Optional[str] = None,
    thread_id: Optional[str] = None,
) -> None:
    with connect() as conn:
        conn.execute(
            "UPDATE claw_job_runs SET status = ?, finished_at = ?, outcome = ?, message = ?,"
            " delivered = ?, error_code = ?, error = ?, thread_id = COALESCE(?, thread_id)"
            " WHERE id = ?",
            (
                status,
                now_ms(),
                outcome,
                message,
                1 if delivered else 0,
                error_code,
                error,
                thread_id,
                run_id,
            ),
        )
        job = conn.execute("SELECT job_id FROM claw_job_runs WHERE id = ?", (run_id,)).fetchone()
        if job is not None:
            conn.execute(
                "DELETE FROM claw_job_runs WHERE job_id = ? AND id NOT IN (SELECT id FROM"
                " claw_job_runs WHERE job_id = ? ORDER BY created_at DESC LIMIT ?)",
                (job["job_id"], job["job_id"], RUN_HISTORY_LIMIT),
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


def fail_interrupted_runs() -> int:
    with connect() as conn:
        cur = conn.execute(
            "UPDATE claw_job_runs SET status = 'failed', error_code = 'interrupted',"
            " finished_at = ? WHERE status = 'running'",
            (now_ms(),),
        )
        return cur.rowcount
