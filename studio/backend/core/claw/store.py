# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Callable, Iterable, Iterator, Optional
from zoneinfo import ZoneInfo

_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS claw_state (
        key TEXT PRIMARY KEY, value TEXT NOT NULL)""",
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

_ADDED_COLUMNS = (
    ("claw_inbound", "restarts", "INTEGER NOT NULL DEFAULT 0"),
    ("claw_job_runs", "restarts", "INTEGER NOT NULL DEFAULT 0"),
    ("claw_job_runs", "attempt", "INTEGER NOT NULL DEFAULT 0"),
    ("claw_job_runs", "not_before", "INTEGER"),
    ("claw_jobs", "completed_at", "INTEGER"),
    ("claw_jobs", "reasoning_effort", "TEXT"),
    ("claw_job_runs", "model", "TEXT"),
    ("claw_jobs", "goal", "TEXT NOT NULL DEFAULT ''"),
    ("claw_jobs", "focus", "TEXT NOT NULL DEFAULT ''"),
    ("claw_jobs", "state", "TEXT NOT NULL DEFAULT ''"),
)

RUN_HISTORY_LIMIT = 50
MAX_RESTARTS = 2

_schema_lock = threading.Lock()
_schema_ready: set[str] = set()


def now_ms() -> int:
    return int(time.time() * 1000)


def local_time(ms: int, tz: str) -> datetime:
    try:
        zone = ZoneInfo(tz)
    except Exception:
        zone = ZoneInfo("UTC")
    return datetime.fromtimestamp(ms / 1000, tz = timezone.utc).astimezone(zone)


@contextmanager
def connect(begin: Optional[str] = None) -> Iterator[sqlite3.Connection]:
    from storage import studio_db
    with studio_db.connection() as conn:
        key = str(studio_db.studio_db_path())
        if key not in _schema_ready:
            with _schema_lock:
                for statement in _SCHEMA:
                    conn.execute(statement)
                for table, column, kind in _ADDED_COLUMNS:
                    known = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}
                    if column not in known:
                        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {kind}")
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


def get_states(keys: Iterable[str]) -> dict[str, Any]:
    wanted = list(keys)
    marks = ", ".join("?" * len(wanted))
    with connect() as conn:
        rows = conn.execute(f"SELECT key, value FROM claw_state WHERE key IN ({marks})", wanted)
        found = {}
        for row in rows:
            try:
                found[row["key"]] = json.loads(row["value"])
            except ValueError:
                pass
    return found


def latest_runs() -> dict[str, dict]:
    with connect() as conn:
        rows = conn.execute(
            "SELECT * FROM claw_job_runs r WHERE created_at = (SELECT MAX(created_at)"
            " FROM claw_job_runs WHERE job_id = r.job_id)"
        ).fetchall()
    return {row["job_id"]: _run_from_row(row) for row in rows}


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


def erase() -> None:
    with connect("BEGIN IMMEDIATE") as conn:
        for table in ("claw_job_runs", "claw_jobs", "claw_inbound", "claw_outbox", "claw_state"):
            conn.execute(f"DELETE FROM {table}")
        conn.commit()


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


# Rows queued for another (bot id, chat id) binding are never answered or sent.
Binding = Optional[tuple[Optional[int], int]]


def _owned(binding: Binding) -> tuple[str, tuple]:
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
    where, args = _owned(binding)
    with connect() as conn:
        rows = conn.execute(
            f"SELECT * FROM claw_inbound WHERE status = 'queued' AND {where}"
            " ORDER BY created_at, rowid",
            args,
        ).fetchall()
    return [_inbound_from_row(row) for row in rows]


def remove_queued(inbound_id: str) -> str:
    with connect() as conn:
        if conn.execute(
            "UPDATE claw_inbound SET status = 'removed' WHERE id = ? AND status = 'queued'",
            (inbound_id,),
        ).rowcount:
            return "removed"
        row = conn.execute("SELECT status FROM claw_inbound WHERE id = ?", (inbound_id,)).fetchone()
    return "unknown" if row is None or row["status"] == "removed" else "started"


def thread_busy(thread_id: str, binding: Binding) -> bool:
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


def set_inbound_text(inbound_id: str, text: str, files: list[dict]) -> None:
    with connect() as conn:
        conn.execute(
            "UPDATE claw_inbound SET text = ?, files_json = ? WHERE id = ?",
            (text, json.dumps(files), inbound_id),
        )


def claim_inbound(ids: list[str]) -> list[str]:
    with connect() as conn:
        return [
            i
            for i in ids
            if conn.execute(
                "UPDATE claw_inbound SET status = 'running' WHERE id = ? AND status = 'queued'",
                (i,),
            ).rowcount
        ]


def give_up_running() -> int:
    with connect() as conn:
        return conn.execute(
            "UPDATE claw_inbound SET status = 'failed' WHERE status = 'running' AND restarts >= ?",
            (MAX_RESTARTS,),
        ).rowcount


def requeue_running() -> int:
    with connect() as conn:
        return conn.execute(
            "UPDATE claw_inbound SET status = 'queued', restarts = restarts + 1"
            " WHERE status = 'running'"
        ).rowcount


def release_running() -> None:
    with connect() as conn:
        for table in ("claw_inbound", "claw_job_runs"):
            conn.execute(f"UPDATE {table} SET status = 'queued' WHERE status = 'running'")


def requeue_answered(inbound_id: str) -> bool:
    with connect() as conn:
        return bool(
            conn.execute(
                "UPDATE claw_inbound SET status = 'queued', restarts = 0"
                " WHERE id = ? AND status IN ('done', 'failed')",
                (inbound_id,),
            ).rowcount
        )


def requeue_failed(thread_id: str, binding: Binding) -> int:
    where, args = _owned(binding)
    with connect() as conn:
        return conn.execute(
            "UPDATE claw_inbound SET status = 'queued', restarts = 0"
            f" WHERE status = 'failed' AND {where}"
            " AND thread_id IS ? AND created_at > (SELECT COALESCE(MAX(created_at), 0) FROM"
            f" claw_inbound WHERE {where} AND status NOT IN ('failed', 'removed'))",
            (*args, thread_id, *args),
        ).rowcount


def record_answer(inbound_ids: list[str], entries: list[dict]) -> None:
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
        "goal": row["goal"],
        "focus": row["focus"],
        "state": row["state"],
        "kind": row["kind"],
        "schedule": json.loads(row["schedule_json"]),
        "timezone": row["timezone"],
        "enabled": bool(row["enabled"]),
        "deliver": row["deliver"],
        "model": row["model"],
        "reasoningEffort": row["reasoning_effort"],
        "timeoutS": row["timeout_s"],
        "nextRunAt": row["next_run_at"],
        "anchorAt": row["anchor_at"],
        "consecutiveFailures": row["consecutive_failures"],
        "createdAt": row["created_at"],
        "completedAt": row["completed_at"],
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
    reasoning_effort: Optional[str] = None,
    goal: str = "",
    focus: str = "",
) -> dict:
    now = now_ms()
    job_id = str(uuid.uuid4())
    with connect() as conn:
        conn.execute(
            "INSERT INTO claw_jobs (id, slug, title, kind, schedule_json, timezone, deliver, model,"
            " timeout_s, next_run_at, anchor_at, created_at, updated_at, reasoning_effort,"
            " goal, focus) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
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
                reasoning_effort,
                goal,
                focus,
            ),
        )
        row = conn.execute("SELECT * FROM claw_jobs WHERE id = ?", (job_id,)).fetchone()
    return _job_from_row(row)


_JOB_COLUMNS = {
    "title": "title",
    "goal": "goal",
    "focus": "focus",
    "state": "state",
    "schedule": "schedule_json",
    "enabled": "enabled",
    "deliver": "deliver",
    "nextRunAt": "next_run_at",
    "anchorAt": "anchor_at",
    "consecutiveFailures": "consecutive_failures",
    "timeoutS": "timeout_s",
    "timezone": "timezone",
    "completedAt": "completed_at",
    "model": "model",
    "reasoningEffort": "reasoning_effort",
}


def update_job(job_id: str, **fields: Any) -> Optional[dict]:
    sets, values = [], []
    if fields.get("enabled"):
        fields["completedAt"] = None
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


def delete_run_threads(threads: list[str]) -> None:
    with connect() as conn:
        _delete_threads(conn, threads)


def _delete_threads(conn: sqlite3.Connection, threads: list[str]) -> None:
    from routes.chat_history import _forget_prompts
    from storage.studio_db import delete_chat_threads_in

    delete_chat_threads_in(conn, threads)
    _forget_prompts(threads)


def _delete_runs(conn: sqlite3.Connection, where: str, args: tuple) -> None:
    rows = conn.execute(
        f"SELECT id, thread_id FROM claw_job_runs WHERE status != 'running' AND {where}", args
    ).fetchall()
    if not rows:
        return
    conn.executemany("DELETE FROM claw_job_runs WHERE id = ?", [(row["id"],) for row in rows])
    threads = [row["thread_id"] for row in rows if row["thread_id"]]
    if threads:
        _delete_threads(conn, threads)


def delete_job(job_id: str) -> None:
    with connect() as conn:
        # A run waiting to be tried again has a conversation too; one that is going removes its own.
        _delete_runs(conn, "job_id = ?", (job_id,))
        conn.execute("DELETE FROM claw_jobs WHERE id = ?", (job_id,))


def claim_due_runs(now: int, following: Callable[[dict], Optional[int]]) -> int:
    """One transaction: a restart must never advance a schedule without leaving the run it owes."""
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
            "SELECT MIN(due) AS due FROM (SELECT next_run_at AS due FROM claw_jobs WHERE enabled = 1"
            " UNION ALL SELECT not_before FROM claw_job_runs WHERE status = 'queued')"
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
        "attempt": row["attempt"],
        "retryAt": row["not_before"] if row["status"] == "queued" else None,
        "restarts": row["restarts"],
        "model": row["model"],
    }


def request_run(job_id: str) -> Optional[dict]:
    with connect("BEGIN IMMEDIATE") as conn:
        busy = conn.execute(
            "SELECT * FROM claw_job_runs WHERE job_id = ? AND status IN ('queued', 'running')",
            (job_id,),
        ).fetchone()
        if busy:
            if busy["status"] != "queued" or (busy["not_before"] or 0) <= now_ms():
                return None
            conn.execute(
                "UPDATE claw_job_runs SET not_before = NULL, source = 'manual' WHERE id = ?",
                (busy["id"],),
            )
            return _run_from_row(
                conn.execute("SELECT * FROM claw_job_runs WHERE id = ?", (busy["id"],)).fetchone()
            )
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
            "SELECT * FROM claw_job_runs WHERE status = 'queued'"
            " AND (not_before IS NULL OR not_before <= ?) ORDER BY created_at",
            (now_ms(),),
        ).fetchall()
    return [_run_from_row(row) for row in rows]


def requeue_running_runs() -> int:
    with connect() as conn:
        return conn.execute(
            "UPDATE claw_job_runs SET status = 'queued', restarts = restarts + 1"
            " WHERE status = 'running' AND restarts < ?",
            (MAX_RESTARTS,),
        ).rowcount


def interrupted_runs() -> list[dict]:
    with connect() as conn:
        rows = conn.execute(
            "SELECT * FROM claw_job_runs WHERE status = 'running' AND restarts >= ?",
            (MAX_RESTARTS,),
        ).fetchall()
    return [_run_from_row(row) for row in rows]


def stop_run(
    job_id: str, running: bool, following: Callable[[dict], Optional[int]]
) -> Optional[dict]:
    with connect("BEGIN IMMEDIATE") as conn:
        row = conn.execute(
            "SELECT * FROM claw_job_runs WHERE job_id = ? AND status IN ('queued', ?)",
            (job_id, "running" if running else "queued"),
        ).fetchone()
        if row is None:
            return None
        conn.execute(
            "UPDATE claw_job_runs SET status = 'stopped', finished_at = ?, not_before = NULL"
            " WHERE id = ?",
            (now_ms(), row["id"]),
        )
        job = conn.execute(
            "SELECT * FROM claw_jobs WHERE id = ? AND next_run_at <= ?", (job_id, now_ms())
        ).fetchone()
        if job is not None:
            # A run that came due meanwhile would start the job again right after the Stop.
            conn.execute(
                "UPDATE claw_jobs SET next_run_at = ? WHERE id = ?",
                (following(_job_from_row(job)), job_id),
            )
    return _run_from_row(row)


def start_run(run_id: str, thread_id: str) -> bool:
    with connect() as conn:
        before = conn.execute(
            "SELECT thread_id FROM claw_job_runs WHERE id = ?", (run_id,)
        ).fetchone()
        started = conn.execute(
            "UPDATE claw_job_runs SET status = 'running', started_at = ?, thread_id = ?,"
            " not_before = NULL WHERE id = ? AND status = 'queued'",
            (now_ms(), thread_id, run_id),
        ).rowcount
        if started and before["thread_id"] not in (None, thread_id):
            _delete_threads(conn, [before["thread_id"]])
    return bool(started)


def set_run_model(run_id: str, model: Optional[str]) -> None:
    with connect() as conn:
        conn.execute("UPDATE claw_job_runs SET model = ? WHERE id = ?", (model, run_id))


def retry_run(
    run_id: str,
    at: int,
    error_code: str,
    error: Optional[str],
    counts: bool = True,
) -> None:
    with connect() as conn:
        conn.execute(
            "UPDATE claw_job_runs SET status = 'queued', attempt = attempt + ?, not_before = ?,"
            " error_code = ?, error = ? WHERE id = ?",
            (int(counts), at, error_code, error, run_id),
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
            _delete_runs(
                conn,
                "job_id = ? AND id NOT IN (SELECT id FROM"
                " claw_job_runs WHERE job_id = ? ORDER BY created_at DESC LIMIT ?) AND id IS NOT"
                " (SELECT id FROM claw_job_runs WHERE job_id = ? AND delivered = 1"
                " ORDER BY created_at DESC LIMIT 1)",
                (job["job_id"], job["job_id"], RUN_HISTORY_LIMIT, job["job_id"]),
            )


def delete_run(run_id: str) -> None:
    """With its conversation: a run that is tried again has one from the last time."""
    with connect() as conn:
        _delete_runs(conn, "id = ?", (run_id,))


def recent_runs(job_id: str, limit: int = 10) -> list[dict]:
    with connect() as conn:
        rows = conn.execute(
            "SELECT * FROM claw_job_runs WHERE job_id = ? ORDER BY created_at DESC LIMIT ?",
            (job_id, limit),
        ).fetchall()
    return [_run_from_row(row) for row in rows]


def last_delivered_message(job_id: str) -> Optional[str]:
    with connect() as conn:
        row = conn.execute(
            "SELECT message FROM claw_job_runs WHERE job_id = ? AND delivered = 1"
            " ORDER BY created_at DESC LIMIT 1",
            (job_id,),
        ).fetchone()
    return row["message"] if row else None


def prune_inbound(before_ms: int, batch: int = 500) -> int:
    """Finished messages of a conversation with a failed one stay: requeue_failed needs them."""
    removed = 0
    while True:
        with connect() as conn:
            count = conn.execute(
                "DELETE FROM claw_inbound WHERE id IN (SELECT id FROM claw_inbound d"
                " WHERE d.status IN ('done', 'removed') AND d.created_at < ? AND NOT EXISTS"
                " (SELECT 1 FROM claw_inbound f WHERE f.status = 'failed'"
                " AND f.thread_id IS d.thread_id) LIMIT ?)",
                (before_ms, batch),
            ).rowcount
        removed += count
        if count < batch:
            return removed
