# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import secrets
import sqlite3
import threading
import time
import weakref
from collections import deque
from functools import partial
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, NamedTuple, Optional, Union

from storage.studio_db import (
    get_connection,
    insert_server_chat_message,
    json_text,
    on_wal_keeper_closed,
    reclaim_free_space,
)
from utils.account_context import current_account_id
from utils.paths import studio_db_path

ACTIVE_STATUSES = frozenset({"queued", "running", "cancelling"})
TERMINAL_STATUSES = frozenset({"cancelled", "completed", "failed"})
ALL_STATUSES = ACTIVE_STATUSES | TERMINAL_STATUSES
_TERMINAL_EVENTS = frozenset(f"run.{status}" for status in TERMINAL_STATUSES)
_EVENTS_LOCK = threading.RLock()


class _RunWaiters:
    __slots__ = ("changed", "commits", "parked")

    def __init__(self) -> None:
        self.changed = threading.Condition(_EVENTS_LOCK)
        self.commits = 0
        self.parked = 0


_RUN_WAITERS: dict[str, _RunWaiters] = {}
_RUN_TOMBSTONE_PREFIX = "chat-generation-run-tombstone:"
ChatGenerationEventInput = Union[tuple[str, dict[str, Any]], tuple[str, dict[str, Any], int]]

# Long enough for every connected tab to finish its replay.
_PRUNE_AFTER_MS = 60 * 60 * 1000
_PRUNE_BATCH_EVENTS = 2000
# Between batches, so a reply being streamed or saved gets the write lock.
_PRUNE_PAUSE_SECONDS = 0.01
# The shrinking rewrite blocks writes (sends fail after 5s), so large ones wait until chats sit unused.
_PRUNE_MAX_REWRITE_BYTES = 128 * 1024 * 1024
_PRUNE_MAX_UNUSED_REWRITE_BYTES = 1024 * 1024 * 1024
_PRUNE_UNUSED_SECONDS = 30 * 60
# The computer may sleep between sweeps, so cap what each adds.
_PRUNE_UNUSED_STEP_SECONDS = 2 * 60
# Per database: (chat history revision, time read, seconds unchanged).
_chat_use: dict[Path, tuple[Optional[int], float, float]] = {}

_schema_ready: set[Path] = set()
_schema_lock = threading.Lock()

# One connection per (thread, account), keyed by account id, not resolved path.
_pool = threading.local()


class _PoolEntry:
    __slots__ = ("key", "conn", "busy", "schema_ready", "generation", "_closer", "__weakref__")

    def __init__(self, key: str, conn: sqlite3.Connection, schema_ready: Any, generation: int):
        self.key = key
        self.conn = conn
        self.busy = True
        self.schema_ready = schema_ready
        self.generation = generation
        # Runs when the last reference goes, e.g. at thread-local teardown.
        self._closer = weakref.finalize(self, _close_quietly, conn, os.getpid())

    def release(self) -> None:
        self._closer()


class _Borrowed:
    """close() returns the cached connection to the cache, since every _connect() caller calls it."""

    __slots__ = ("_conn", "_key", "_released")

    def __init__(self, conn: sqlite3.Connection, key: str) -> None:
        object.__setattr__(self, "_conn", conn)
        object.__setattr__(self, "_key", key)
        object.__setattr__(self, "_released", False)

    def close(self) -> None:
        if self._released:
            return
        object.__setattr__(self, "_released", True)
        # A connection left mid-transaction would leak work to the next borrower.
        reusable = True
        try:
            if self._conn.in_transaction:
                self._conn.rollback()
        except Exception:
            # Still in a transaction: the next borrower could commit this caller's work.
            reusable = False
        park = False
        with _pool_lock:
            entry = getattr(_pool, "entry", None)
            if entry is not None and entry.conn is self._conn:
                if reusable and entry.generation == _pool_generation:
                    entry.busy = False
                    park = True
                else:
                    _pool.entry = None
                    _unregister_locked(entry)
        if not park:
            self._conn.close()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._conn, name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(self._conn, name, value)


# Weak refs so dead sweeper threads leak no FDs; listed so retirement can close idle handles (Windows rename).
_pool_registry: list[weakref.ref[_PoolEntry]] = []
_pool_generation = 0
_pool_lock = threading.Lock()


# Closing or freeing a handle in a forked child can block on a lock held at fork.
_inherited_by_fork: list[sqlite3.Connection] = []


def _close_quietly(conn: sqlite3.Connection, owner_pid: int) -> None:
    if os.getpid() != owner_pid:
        _inherited_by_fork.append(conn)
        return
    try:
        conn.close()
    except Exception:
        pass


def _live_entries_locked() -> list[_PoolEntry]:
    """Caller holds _pool_lock."""
    live: list[_PoolEntry] = []
    surviving: list[weakref.ref[_PoolEntry]] = []
    for ref in _pool_registry:
        entry = ref()
        if entry is not None:
            live.append(entry)
            surviving.append(ref)
    _pool_registry[:] = surviving
    return live


def _unregister_locked(entry: _PoolEntry | None) -> None:
    """Caller holds _pool_lock. No weakref callback: GC could fire it while that lock is held."""
    surviving: list[weakref.ref[_PoolEntry]] = []
    for ref in _pool_registry:
        alive = ref()
        if alive is None or alive is entry:
            continue
        surviving.append(ref)
    _pool_registry[:] = surviving


def _discard_all_pooled() -> None:
    """A busy connection is closed by its borrower on return; closing it now would fail its query."""
    global _pool_generation
    with _pool_lock:
        _pool_generation += 1
        entries = _live_entries_locked()
        _pool_registry.clear()
    for entry in entries:
        if entry.busy:
            continue
        entry.release()


def reset_connection_pool_for_tests() -> None:
    _discard_all_pooled()


# Closing the keeper checkpoints and removes -wal (#9934); a pooled conn would block that.
on_wal_keeper_closed(_discard_all_pooled)


class ChatGenerationConflictError(RuntimeError):
    pass


def now_ms() -> int:
    return int(time.time() * 1000)


def reset_schema_state_for_tests() -> None:
    _discard_all_pooled()
    with _schema_lock:
        _schema_ready.clear()


def _database_path(conn: sqlite3.Connection) -> Path:
    row = conn.execute("PRAGMA database_list").fetchone()
    return Path(row[2]) if row and row[2] else studio_db_path()


def _connect() -> sqlite3.Connection:
    """Key by account id, not path: tests pin zero root resolutions on a warm connect."""
    key = current_account_id() or ""
    reuse = None
    superseded = None
    # Under the lock, or an invalidator can close this entry before the busy flip.
    with _pool_lock:
        generation_before = _pool_generation
        entry = getattr(_pool, "entry", None)
        if entry is not None and entry.generation != _pool_generation:
            _pool.entry = None
            entry = None
        if entry is not None and not entry.busy:
            if entry.key == key and entry.schema_ready is _schema_ready:
                entry.busy = True
                reuse = entry.conn
            else:
                superseded = entry.conn
                _unregister_locked(entry)
                _pool.entry = None
            entry = None if reuse is None else entry
    if reuse is not None:
        return _Borrowed(reuse, key)
    if superseded is not None:
        try:
            superseded.close()
        except Exception:
            pass
        entry = None

    conn, migrated = _prepare_connection()
    # Never pool unmigrated or nested connections: migration must retry, transactions must not merge.
    if entry is None and migrated:
        with _pool_lock:
            # Use the generation read BEFORE preparing, or an invalidation during open is missed.
            if _pool_generation == generation_before:
                entry = _PoolEntry(key, conn, _schema_ready, generation_before)
                _pool.entry = entry
                _unregister_locked(None)
                _pool_registry.append(weakref.ref(entry))
                return _Borrowed(conn, key)
    return conn


def _prepare_connection() -> tuple[sqlite3.Connection, bool]:
    """Returns False while the lease ALTER is blocked, so the next call retries."""
    conn = get_connection(check_same_thread = False)
    db_path = _database_path(conn)
    if db_path in _schema_ready:
        return conn, True
    try:
        with _schema_lock:
            schema_path = db_path.resolve()
            if schema_path not in _schema_ready:
                columns = {
                    row[1]
                    for row in conn.execute("PRAGMA table_info(chat_generation_runs)").fetchall()
                }
                for column, spec in (
                    ("progress_at", "INTEGER"),
                    ("progress_tokens", "INTEGER NOT NULL DEFAULT 0"),
                ):
                    if column in columns:
                        continue
                    try:
                        conn.execute(f"ALTER TABLE chat_generation_runs ADD COLUMN {column} {spec}")
                    except sqlite3.OperationalError as exc:
                        # Another process migrated the same database first.
                        if "duplicate column" not in str(exc).lower():
                            raise
                conn.commit()
                _schema_ready.add(schema_path)
    except sqlite3.OperationalError:
        # A writer holds the db; columns are additive, so migrate later.
        conn.rollback()
    except Exception:
        conn.close()
        raise
    return conn, db_path.resolve() in _schema_ready


_SPLICE_OK_SQL = "json_valid({0}) AND instr({0}, char(10))=0 AND instr({0}, char(13))=0"


def _execute_splice(
    conn: sqlite3.Connection, query: str, column: str, params: tuple
) -> sqlite3.Cursor:
    """{} in query becomes a check that column is one line of valid JSON."""
    global _SPLICE_OK_SQL
    try:
        return conn.execute(query.format(_SPLICE_OK_SQL.format(column)), params)
    except sqlite3.OperationalError as exc:
        # SQLite built without JSON1: re-encode every row.
        if "json_valid" not in str(exc):
            raise
        _SPLICE_OK_SQL = "0"
        return conn.execute(query.format("0"), params)


def _dumps_payload(payload: Any) -> str:
    return json_text(payload, separators = (",", ":"))


def _loads(value: str | None, fallback: Any) -> Any:
    if value is None:
        return fallback
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return fallback


# Outside retry identity, so a retry after a DST offset change still matches.
TIMEZONE_HEADERS_FIELD = "timezone_headers"
# Server-derived attribution; not a credential or part of retry identity.
API_MONITOR_ORIGIN_FIELD = "api_monitor_via_api_key"
CHAT_MODEL_FIELD = "use_chat_model"


def canonical_request(
    *,
    thread_id: str,
    user_message_id: str,
    assistant_message_id: str,
    request_payload: dict[str, Any],
    roleplay: Optional[dict[str, Any]] = None,
) -> tuple[str, str]:
    request_json = _dumps_payload(request_payload)
    identity = {
        "threadId": thread_id,
        "userMessageId": user_message_id,
        "assistantMessageId": assistant_message_id,
        "requestPayload": {
            key: value
            for key, value in request_payload.items()
            if key not in (TIMEZONE_HEADERS_FIELD, API_MONITOR_ORIGIN_FIELD, CHAT_MODEL_FIELD)
        },
    }
    # Omitted when unset, so requests without it hash as before.
    if roleplay:
        identity["replyMetadata"] = {"roleplay": roleplay}
    identity = json_text(identity, sort_keys = True, separators = (",", ":"))
    return request_json, hashlib.sha256(identity.encode("utf-8")).hexdigest()


def _run_from_row(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "threadId": row["thread_id"],
        "userMessageId": row["user_message_id"],
        "assistantMessageId": row["assistant_message_id"],
        "requestHash": row["request_hash"],
        "requestPayload": _loads(row["request_json"], {}),
        "status": row["status"],
        "cancelRequested": bool(row["cancel_requested"]),
        "lastEventSeq": int(row["last_event_seq"]),
        "finishReason": row["finish_reason"],
        "error": row["error_message"],
        "createdAt": int(row["created_at"]),
        "updatedAt": int(row["updated_at"]),
        "startedAt": row["started_at"],
        "completedAt": row["completed_at"],
    }


def _shown_seq(conn: sqlite3.Connection, run_id: str, stored: int) -> int:
    live = _live_run(conn, run_id)
    return stored if live is None else max(stored, live.last_seq)


def _shown_run(conn: sqlite3.Connection, row: sqlite3.Row) -> dict[str, Any]:
    run = _run_from_row(row)
    run["lastEventSeq"] = _shown_seq(conn, run["id"], run["lastEventSeq"])
    return run


# Older runs hold the whole request in their own row.
_REQUEST_JSON_SQL = "COALESCE(q.request_json, r.request_json)"
_RUNS_SQL = "chat_generation_runs r LEFT JOIN chat_generation_requests q ON q.run_id=r.id"
# Must precede r.*, whose request_json lacks messages: name lookup takes the first match.
_SELECT_RUN = f"SELECT {_REQUEST_JSON_SQL} AS request_json, r.* FROM {_RUNS_SQL}"


def _request_without_messages(request: dict[str, Any]) -> str:
    return _dumps_payload({key: value for key, value in request.items() if key != "messages"})


def _apply_anthropic_workspace_event(
    conn: sqlite3.Connection, run_id: str, event: dict[str, Any]
) -> None:
    kind = event.get("type")
    container = event.get("container_id")
    if kind == "container_invalidated":
        container = None
    elif kind != "container_ready" or not isinstance(container, str) or not container:
        return

    run = conn.execute(
        "SELECT thread_id, request_json, anthropic_workspace_applied FROM chat_generation_runs WHERE id=?",
        (run_id,),
    ).fetchone()
    request = _loads(run["request_json"], {})
    # Saved connections can omit provider_type. The server tags the event after routing.
    if not isinstance(request, dict) or not (
        request.get("provider_id") or request.get("provider_type") == "anthropic"
    ):
        return
    applied = run["anthropic_workspace_applied"]
    # SQL NULL means no write from this run; JSON null records a cleared workspace.
    expected = (
        request.get("anthropic_code_exec_container_id")
        if applied is None
        else _loads(applied, None)
    )
    changed = conn.execute(
        """UPDATE chat_threads SET anthropic_code_exec_container_id = ?
           WHERE id = ? AND anthropic_code_exec_container_id IS ?""",
        (container, run["thread_id"], expected),
    )
    if changed.rowcount:
        conn.execute(
            "UPDATE chat_generation_runs SET anthropic_workspace_applied=? WHERE id=?",
            (json.dumps(container), run_id),
        )


class _EventRow(NamedTuple):
    seq: int
    type: str
    # Spliced into SSE frames as is: must stay _dumps_payload output.
    payload_json: str
    created: int
    workspace_event: Optional[dict[str, Any]]


def _event_rows(events: Iterable[ChatGenerationEventInput], after: int) -> list[_EventRow]:
    batch_created = now_ms()
    rows = []
    for seq, event in enumerate(events, after + 1):
        event_type, payload = event[:2]
        tool_event = payload.get("_toolEvent") if event_type == "chunk" else None
        if not (isinstance(tool_event, dict) and tool_event.get("provider_type") == "anthropic"):
            tool_event = None
        rows.append(
            _EventRow(
                seq,
                event_type,
                _dumps_payload(payload),
                event[2] if len(event) == 3 else batch_created,
                tool_event,
            )
        )
    return rows


class LiveRun:
    """Lock order: the database's write lock, then ``lock``; publish() never waits."""

    __slots__ = ("run_id", "path", "lock", "rows", "last_seq", "closed")

    def __init__(self, run_id: str, path: Path, last_seq: int) -> None:
        self.run_id = run_id
        self.path = path
        self.lock = threading.RLock()
        self.rows: deque[_EventRow] = deque()
        self.last_seq = last_seq
        self.closed = False

    def publish(self, events: Iterable[ChatGenerationEventInput]) -> bool:
        if not self.lock.acquire(blocking = False):
            return False
        try:
            if not self.closed:
                rows = _event_rows(events, self.last_seq)
                if rows:
                    self.rows.extend(rows)
                    self.last_seq = rows[-1].seq
        finally:
            self.lock.release()
        _wake_followers(self.run_id)
        return True

    def after(self, seq: int) -> list[_EventRow]:
        with self.lock:
            return [row for row in self.rows if row.seq > seq]

    def written(self, seq: int) -> None:
        with self.lock:
            while self.rows and self.rows[0].seq <= seq:
                self.rows.popleft()
            self.last_seq = max(self.last_seq, seq)

    def close(self) -> None:
        with self.lock:
            self.closed = True
            self.rows.clear()
        with _LIVE_LOCK:
            runs = _LIVE.get(self.run_id, {})
            if runs.get(self.path) is self:
                del runs[self.path]
            if not runs:
                _LIVE.pop(self.run_id, None)


_LIVE: dict[str, dict[Path, LiveRun]] = {}
_LIVE_LOCK = threading.Lock()
# Another server may share the database, but only the one running a reply numbers its events.
_RUNNING_HERE: set[tuple[Path, str]] = set()


def _live_run(conn: sqlite3.Connection, run_id: str) -> Optional[LiveRun]:
    if run_id not in _LIVE:
        return None
    path = _database_path(conn)
    with _LIVE_LOCK:
        return _LIVE.get(run_id, {}).get(path)


def open_live_run(run_id: str, worker_token: str) -> Optional[LiveRun]:
    conn = _connect()
    try:
        # Held until registered: a stop committing meanwhile would take the first chunk's number.
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            "SELECT last_event_seq FROM chat_generation_runs WHERE id=? AND worker_token=?",
            (run_id, worker_token),
        ).fetchone()
        if row is None:
            return None
        path = _database_path(conn)
        live = LiveRun(run_id, path, int(row["last_event_seq"]))
        with _LIVE_LOCK:
            _LIVE.setdefault(run_id, {})[path] = live
        return live
    finally:
        conn.rollback()
        conn.close()


@contextlib.contextmanager
def _holding_live(conn: sqlite3.Connection, run_id: str) -> Iterator[Optional[LiveRun]]:
    live = _live_run(conn, run_id)
    if live is None:
        yield None
        return
    with live.lock:
        yield live


def _sync_commits(conn: sqlite3.Connection, level: Any = "FULL") -> int:
    """FULL by default: WAL's NORMAL can lose all since the last checkpoint on power loss."""
    before = int(conn.execute("PRAGMA synchronous").fetchone()[0])
    conn.execute(f"PRAGMA synchronous={level}")
    return before


def flush_events(run_id: str) -> None:
    conn = _connect()
    try:
        live = _live_run(conn, run_id)
        if live is None:
            return
        sync = _sync_commits(conn)
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT status, last_event_seq FROM chat_generation_runs WHERE id=?", (run_id,)
            ).fetchone()
            if row is None:
                raise KeyError(run_id)
            if row["status"] not in ACTIVE_STATUSES:
                conn.commit()
                live.close()
                return
            # Not all of live.rows: another flush may have just committed some.
            rows = live.after(int(row["last_event_seq"]))
            if rows:
                _write_events_locked(conn, run_id, rows)
                _touch_progress_locked(conn, run_id, sum(row.type == "chunk" for row in rows))
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            _sync_commits(conn, sync)
        if rows:
            live.written(rows[-1].seq)
    finally:
        conn.close()


def flush_shown_text(messages: Iterable[dict[str, Any]]) -> None:
    for message in messages:
        metadata = message.get("metadata")
        run_id = metadata.get("generationRunId") if isinstance(metadata, dict) else None
        if isinstance(run_id, str) and run_id in _LIVE:
            with contextlib.suppress(KeyError, sqlite3.Error):
                flush_events(run_id)


def _write_events_locked(conn: sqlite3.Connection, run_id: str, rows: list[_EventRow]) -> None:
    for row in rows:
        conn.execute(
            """INSERT INTO chat_generation_events
               (run_id, seq, event_type, payload_json, created_at)
               VALUES (?, ?, ?, ?, ?)""",
            (run_id, row.seq, row.type, row.payload_json, row.created),
        )
        if row.workspace_event is not None:
            _apply_anthropic_workspace_event(conn, run_id, row.workspace_event)
    if rows:
        conn.execute(
            "UPDATE chat_generation_runs SET last_event_seq=?, updated_at=? WHERE id=?",
            (rows[-1].seq, now_ms(), run_id),
        )


def _append_events_locked(
    conn: sqlite3.Connection, run_id: str, events: Iterable[ChatGenerationEventInput]
) -> list[int]:
    row = conn.execute(
        "SELECT last_event_seq FROM chat_generation_runs WHERE id=?",
        (run_id,),
    ).fetchone()
    if row is None:
        raise KeyError(run_id)
    stored = int(row["last_event_seq"])
    live = _live_run(conn, run_id)
    unwritten = live.after(stored) if live is not None else []
    added = _event_rows(events, unwritten[-1].seq if unwritten else stored)
    _write_events_locked(conn, run_id, [*unwritten, *added])
    if unwritten:
        _touch_progress_locked(conn, run_id, sum(row.type == "chunk" for row in unwritten))
    return [row.seq for row in added]


def _missing_lease_columns(exc: sqlite3.OperationalError) -> bool:
    message = str(exc).lower()
    return "no such column" in message and (
        "progress_at" in message or "progress_tokens" in message
    )


def _touch_progress_locked(conn: sqlite3.Connection, run_id: str, tokens: int) -> None:
    """progress_at is MAX(stored, now), so a clock step back cannot age a live run."""
    now = now_ms()
    try:
        conn.execute(
            """UPDATE chat_generation_runs
               SET progress_at=MAX(COALESCE(progress_at, 0), ?),
                   updated_at=MAX(COALESCE(updated_at, 0), ?),
                   progress_tokens=COALESCE(progress_tokens, 0) + ?
               WHERE id=?""",
            (now, now, max(0, int(tokens)), run_id),
        )
    except sqlite3.OperationalError as exc:
        if not _missing_lease_columns(exc):
            raise


def _commit(
    conn: sqlite3.Connection,
    *,
    notify: bool = False,
    run_id: str | None = None,
    live: Optional[LiveRun] = None,
) -> None:
    written = None
    if live is not None:
        written = conn.execute(
            "SELECT last_event_seq FROM chat_generation_runs WHERE id=?", (live.run_id,)
        ).fetchone()
    conn.commit()
    if written is not None:
        live.written(int(written["last_event_seq"]))
    if notify:
        _wake_followers(run_id)


def _wake_followers(run_id: str | None) -> None:
    with _EVENTS_LOCK:
        if run_id is None:
            slots = list(_RUN_WAITERS.values())
        else:
            slot = _RUN_WAITERS.get(run_id)
            slots = [slot] if slot is not None else []
        for slot in slots:
            slot.commits += 1
            slot.changed.notify_all()


def _sync_assistant_status_locked(
    conn: sqlite3.Connection,
    run_id: str,
    status: str,
    quote_cut: bool = False,
    repeating: bool = False,
    token_limit: bool = False,
) -> None:
    row = conn.execute(
        """SELECT r.assistant_message_id, r.finish_reason, m.metadata_json
           FROM chat_generation_runs r
           LEFT JOIN chat_messages m ON m.id=r.assistant_message_id
           WHERE r.id=?""",
        (run_id,),
    ).fetchone()
    if row is None or row["metadata_json"] is None:
        return
    metadata = _loads(row["metadata_json"], {})
    if not isinstance(metadata, dict) or metadata.get("generationRunId") not in (None, run_id):
        return
    metadata.update(
        {
            "generationRunId": run_id,
            "generationStatus": status,
            "serverManaged": True,
        }
    )
    if status == "cancelled":
        metadata["incomplete"] = {"reason": "cancelled"}
    elif status == "failed":
        metadata["incomplete"] = {"reason": "interrupted"}
    elif status == "completed":
        if token_limit:
            metadata["incomplete"] = {"reason": "token_limit"}
        elif repeating:
            metadata["incomplete"] = {"reason": "repeating"}
        elif row["finish_reason"] == "length":
            metadata["incomplete"] = {"reason": "length"}
        elif quote_cut:
            metadata["incomplete"] = {"reason": "quote_cut"}
        else:
            metadata.pop("incomplete", None)
    conn.execute(
        "UPDATE chat_messages SET metadata_json=? WHERE id=?",
        (json.dumps(metadata, ensure_ascii = False), row["assistant_message_id"]),
    )


def create_run(
    *,
    run_id: str,
    owner_subject: str,
    thread_id: str,
    user_message_id: str,
    assistant_message_id: str,
    request_payload: dict[str, Any],
    roleplay: Optional[dict[str, Any]] = None,
    claude_parent: Optional[str] = None,
) -> tuple[dict[str, Any], bool]:
    request_json, request_hash = canonical_request(
        thread_id = thread_id,
        user_message_id = user_message_id,
        assistant_message_id = assistant_message_id,
        request_payload = request_payload,
        roleplay = roleplay,
    )
    created = now_ms()
    worker_token = secrets.token_hex(16)
    conn = _connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        existing = conn.execute(
            f"{_SELECT_RUN} WHERE id=?",
            (run_id,),
        ).fetchone()
        if existing is not None:
            if (
                existing["owner_subject"] != owner_subject
                or existing["request_hash"] != request_hash
            ):
                raise ChatGenerationConflictError("Run ID is already bound to another request")
            conn.commit()
            return _shown_run(conn, existing), False
        tombstone = conn.execute(
            "SELECT 1 FROM app_settings WHERE key=?",
            (f"{_RUN_TOMBSTONE_PREFIX}{run_id}",),
        ).fetchone()
        if tombstone is not None:
            raise ChatGenerationConflictError("Run ID has already been used")

        thread = conn.execute("SELECT 1 FROM chat_threads WHERE id=?", (thread_id,)).fetchone()
        user_message = conn.execute(
            "SELECT thread_id, role FROM chat_messages WHERE id=?",
            (user_message_id,),
        ).fetchone()
        if thread is None:
            raise KeyError("thread")
        if (
            user_message is None
            or user_message["thread_id"] != thread_id
            or user_message["role"] != "user"
        ):
            raise ValueError("userMessageId must identify a user message in the thread")
        active = conn.execute(
            """SELECT 1 FROM chat_generation_runs
               WHERE thread_id=? AND status IN ('queued','running','cancelling')""",
            (thread_id,),
        ).fetchone()
        if active is not None:
            raise ChatGenerationConflictError("This thread already has an active generation")

        metadata = {
            **({"roleplay": roleplay} if roleplay else {}),
            **({"claudeParent": claude_parent} if claude_parent else {}),
            "generationRunId": run_id,
            "generationSeq": 0,
            "generationStatus": "queued",
            "serverManaged": True,
        }
        assistant = conn.execute(
            "SELECT * FROM chat_messages WHERE id=?",
            (assistant_message_id,),
        ).fetchone()
        if assistant is None:
            insert_server_chat_message(
                conn,
                assistant_message_id,
                thread_id,
                user_message_id,
                "[]",
                json.dumps(metadata, ensure_ascii = False),
                created,
            )
        else:
            assistant_metadata = _loads(assistant["metadata_json"], {})
            existing_run_id = (
                assistant_metadata.get("generationRunId")
                if isinstance(assistant_metadata, dict)
                else None
            )
            content = _loads(assistant["content_json"], [])
            has_content = isinstance(content, list) and any(
                isinstance(part, dict)
                and (
                    (part.get("type") == "text" and str(part.get("text") or "").strip())
                    or part.get("type") not in (None, "text")
                )
                for part in content
            )
            if (
                assistant["thread_id"] != thread_id
                or assistant["parent_id"] != user_message_id
                or assistant["role"] != "assistant"
                or existing_run_id not in (None, run_id)
                or (existing_run_id is None and has_content)
            ):
                raise ChatGenerationConflictError(
                    "Assistant message does not match this generation run"
                )
            merged_metadata = (
                dict(assistant_metadata) if isinstance(assistant_metadata, dict) else {}
            )
            if not roleplay:
                # A speaker left on the row by an earlier attempt is not this run's.
                merged_metadata.pop("roleplay", None)
            merged_metadata.update(metadata)
            conn.execute(
                "UPDATE chat_messages SET metadata_json=? WHERE id=?",
                (json.dumps(merged_metadata, ensure_ascii = False), assistant_message_id),
            )

        try:
            conn.execute(
                """INSERT INTO chat_generation_runs
                   (id, owner_subject, thread_id, user_message_id, assistant_message_id,
                    request_hash, request_json, worker_token, status, cancel_requested, last_event_seq,
                    created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'queued', 0, 0, ?, ?)""",
                (
                    run_id,
                    owner_subject,
                    thread_id,
                    user_message_id,
                    assistant_message_id,
                    request_hash,
                    _request_without_messages(request_payload),
                    worker_token,
                    created,
                    created,
                ),
            )
        except sqlite3.IntegrityError as exc:
            active = conn.execute(
                """SELECT 1 FROM chat_generation_runs
                   WHERE thread_id=?
                     AND status IN ('queued','running','cancelling')""",
                (thread_id,),
            ).fetchone()
            if active is not None:
                raise ChatGenerationConflictError(
                    "This thread already has an active generation"
                ) from exc
            raise
        conn.execute(
            "INSERT INTO chat_generation_requests (run_id, request_json) VALUES (?, ?)",
            (run_id, request_json),
        )
        _append_events_locked(conn, run_id, [("run.created", {"status": "queued"})])
        row = conn.execute(f"{_SELECT_RUN} WHERE id=?", (run_id,)).fetchone()
        _commit(conn, notify = True, run_id = run_id)
        return _run_from_row(row), True
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def get_run(run_id: str, owner_subject: str | None = None) -> dict[str, Any] | None:
    conn = _connect()
    try:
        if owner_subject is None:
            row = conn.execute(
                f"{_SELECT_RUN} WHERE id=?",
                (run_id,),
            ).fetchone()
        else:
            row = conn.execute(
                f"{_SELECT_RUN} WHERE id=? AND owner_subject=?",
                (run_id, owner_subject),
            ).fetchone()
        return _shown_run(conn, row) if row is not None else None
    finally:
        conn.close()


def get_run_state(run_id: str) -> dict[str, Any] | None:
    conn = _connect()
    try:
        row = conn.execute(
            "SELECT status, last_event_seq, updated_at FROM chat_generation_runs WHERE id=?",
            (run_id,),
        ).fetchone()
        if row is None:
            return None
        return {
            "status": row["status"],
            "lastEventSeq": _shown_seq(conn, run_id, int(row["last_event_seq"])),
            "updatedAt": int(row["updated_at"]),
        }
    finally:
        conn.close()


def get_worker_token(run_id: str) -> str | None:
    conn = _connect()
    try:
        row = conn.execute(
            "SELECT worker_token FROM chat_generation_runs WHERE id=?",
            (run_id,),
        ).fetchone()
        return str(row["worker_token"]) if row is not None else None
    finally:
        conn.close()


def get_worker_run(
    run_id: str, worker_token: str | None = None
) -> tuple[dict[str, Any], str, str] | None:
    conn = _connect()
    try:
        if worker_token is None:
            row = conn.execute(
                f"{_SELECT_RUN} WHERE id=?",
                (run_id,),
            ).fetchone()
        else:
            row = conn.execute(
                f"{_SELECT_RUN} WHERE id=? AND worker_token=?",
                (run_id, worker_token),
            ).fetchone()
        if row is None:
            return None
        return _run_from_row(row), str(row["owner_subject"]), str(row["worker_token"])
    finally:
        conn.close()


def touch_progress(run_id: str) -> None:
    """Covers loads and downloads before the first token, which would otherwise be reaped."""
    conn = _connect()
    try:
        _touch_progress_locked(conn, run_id, 0)
        conn.commit()
    finally:
        conn.close()


def get_progress(run_id: str) -> tuple[int | None, int] | None:
    conn = _connect()
    try:
        try:
            row = conn.execute(
                """SELECT COALESCE(progress_at, started_at, created_at) AS progress_at,
                          COALESCE(progress_tokens, 0) AS progress_tokens
                   FROM chat_generation_runs WHERE id=?""",
                (run_id,),
            ).fetchone()
        except sqlite3.OperationalError as exc:
            if not _missing_lease_columns(exc):
                raise
            row = conn.execute(
                """SELECT COALESCE(started_at, created_at) AS progress_at,
                          0 AS progress_tokens
                   FROM chat_generation_runs WHERE id=?""",
                (run_id,),
            ).fetchone()
        if row is None:
            return None
        progress_at = row["progress_at"]
        return (int(progress_at) if progress_at is not None else None, int(row["progress_tokens"]))
    finally:
        conn.close()


def list_active(thread_id: str) -> list[dict[str, Any]]:
    conn = _connect()
    try:
        rows = conn.execute(
            f"""{_SELECT_RUN}
               WHERE thread_id=?
                 AND status IN ('queued','running','cancelling')
               ORDER BY created_at, id""",
            (thread_id,),
        ).fetchall()
        return [_shown_run(conn, row) for row in rows]
    finally:
        conn.close()


def append_events(
    run_id: str, worker_token: str, events: Iterable[ChatGenerationEventInput]
) -> list[int]:
    batch = list(events)
    if not batch:
        return []
    conn = _connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            "SELECT status FROM chat_generation_runs WHERE id=? AND worker_token=?",
            (run_id, worker_token),
        ).fetchone()
        if row is None:
            raise KeyError(run_id)
        if row["status"] not in ACTIVE_STATUSES:
            conn.commit()
            return []
        with _holding_live(conn, run_id) as live:
            sequences = _append_events_locked(conn, run_id, batch)
            _touch_progress_locked(conn, run_id, sum(1 for event in batch if event[0] == "chunk"))
            _commit(conn, notify = True, run_id = run_id, live = live)
        return sequences
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def mark_running(run_id: str, worker_token: str) -> bool:
    conn = _connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            """SELECT status, cancel_requested FROM chat_generation_runs
               WHERE id=? AND worker_token=?""",
            (run_id, worker_token),
        ).fetchone()
        if row is None:
            raise KeyError(run_id)
        if row["status"] == "running":
            conn.commit()
            return True
        if row["status"] != "queued" or bool(row["cancel_requested"]):
            conn.commit()
            return False
        started = now_ms()
        conn.execute(
            """UPDATE chat_generation_runs
               SET status='running', started_at=COALESCE(started_at, ?), updated_at=?
               WHERE id=?""",
            (started, started, run_id),
        )
        _sync_assistant_status_locked(conn, run_id, "running")
        _append_events_locked(conn, run_id, [("run.started", {"status": "running"})])
        _touch_progress_locked(conn, run_id, 0)
        _RUNNING_HERE.add((_database_path(conn), run_id))
        _commit(conn, notify = True, run_id = run_id)
        return True
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def request_cancel(run_id: str, owner_subject: str | None = None) -> dict[str, Any] | None:
    conn = _connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        sql = f"{_SELECT_RUN} WHERE id=?"
        args: tuple[Any, ...] = (run_id,)
        if owner_subject is not None:
            sql += " AND owner_subject=?"
            args += (owner_subject,)
        row = conn.execute(sql, args).fetchone()
        if row is None:
            conn.commit()
            return None
        status = row["status"]
        # A terminal run may still owe a research bind, which checks cancel_requested.
        if (
            status in {"completed", "failed"}
            and not row["cancel_requested"]
            and _loads(row["request_json"], {}).get("research_handoff")
        ):
            conn.execute(
                "UPDATE chat_generation_runs SET cancel_requested=1, updated_at=? WHERE id=?",
                (now_ms(), run_id),
            )
            row = conn.execute(f"{_SELECT_RUN} WHERE id=?", (run_id,)).fetchone()
        if status in TERMINAL_STATUSES or status == "cancelling":
            conn.commit()
            return _shown_run(conn, row)
        updated = now_ms()
        if status == "queued":
            conn.execute(
                """UPDATE chat_generation_runs
                   SET status='cancelled', cancel_requested=1, finish_reason='cancelled',
                       updated_at=?, completed_at=? WHERE id=?""",
                (updated, updated, run_id),
            )
            _append_events_locked(
                conn,
                run_id,
                [("run.cancelled", {"status": "cancelled", "finishReason": "cancelled"})],
            )
            _sync_assistant_status_locked(conn, run_id, "cancelled")
        else:
            conn.execute(
                """UPDATE chat_generation_runs
                   SET status='cancelling', cancel_requested=1, updated_at=? WHERE id=?""",
                (updated, run_id),
            )
            with _holding_live(conn, run_id) as live:
                if (_database_path(conn), run_id) in _RUNNING_HERE:
                    _append_events_locked(
                        conn, run_id, [("run.cancelling", {"status": "cancelling"})]
                    )
                _sync_assistant_status_locked(conn, run_id, "cancelling")
                updated_row = conn.execute(f"{_SELECT_RUN} WHERE id=?", (run_id,)).fetchone()
                _commit(conn, notify = True, run_id = run_id, live = live)
            return _run_from_row(updated_row)
        updated_row = conn.execute(
            f"{_SELECT_RUN} WHERE id=?",
            (run_id,),
        ).fetchone()
        _commit(conn, notify = True, run_id = run_id)
        return _run_from_row(updated_row)
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def finish_run(
    run_id: str,
    *,
    worker_token: str,
    status: str,
    finish_reason: str | None = None,
    error: str | None = None,
    pending_events: Iterable[ChatGenerationEventInput] = (),
    quote_cut: bool = False,
    repeating: bool = False,
    token_limit: bool = False,
) -> dict[str, Any] | None:
    if status not in TERMINAL_STATUSES:
        raise ValueError(f"Invalid terminal status: {status}")
    conn = _connect()
    sync = None
    try:
        sync = _sync_commits(conn)
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            f"{_SELECT_RUN} WHERE id=? AND worker_token=?",
            (run_id, worker_token),
        ).fetchone()
        if row is None:
            conn.commit()
            return None
        if row["status"] in TERMINAL_STATUSES:
            conn.commit()
            return _run_from_row(row)
        if bool(row["cancel_requested"]):
            status = "cancelled"
            finish_reason = "cancelled"
            error = None
        with _holding_live(conn, run_id) as live:
            _append_events_locked(conn, run_id, list(pending_events))
            terminal_payload: dict[str, Any] = {
                "status": status,
                "finishReason": finish_reason,
            }
            if error:
                terminal_payload["error"] = error
            _append_events_locked(conn, run_id, [(f"run.{status}", terminal_payload)])
            completed = now_ms()
            conn.execute(
                """UPDATE chat_generation_runs
                   SET status=?, finish_reason=?, error_message=?, updated_at=?, completed_at=?
                   WHERE id=?""",
                (status, finish_reason, error, completed, completed, run_id),
            )
            _sync_assistant_status_locked(conn, run_id, status, quote_cut, repeating, token_limit)
            updated = conn.execute(
                f"{_SELECT_RUN} WHERE id=?",
                (run_id,),
            ).fetchone()
            _commit(conn, notify = True, run_id = run_id, live = live)
        if live is not None:
            live.close()
        return _run_from_row(updated)
    except Exception:
        conn.rollback()
        raise
    finally:
        if sync is not None:
            _sync_commits(conn, sync)
        _RUNNING_HERE.discard((_database_path(conn), run_id))
        conn.close()


def settle_server_run(
    run_id: str,
    *,
    worker_token: str,
    status: str,
    content: list[dict[str, Any]],
    metadata: dict[str, Any],
    finish_reason: str | None = None,
    error: str | None = None,
) -> dict[str, Any] | None:
    if status not in TERMINAL_STATUSES:
        raise ValueError(f"Invalid terminal status: {status}")
    conn = _connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            "SELECT * FROM chat_generation_runs WHERE id=? AND worker_token=?",
            (run_id, worker_token),
        ).fetchone()
        if row is None:
            conn.commit()
            return None
        if row["status"] not in TERMINAL_STATUSES:
            terminal: dict[str, Any] = {"status": status, "finishReason": finish_reason}
            if error:
                terminal["error"] = error
            _append_events_locked(conn, run_id, [(f"run.{status}", terminal)])
            completed = now_ms()
            conn.execute(
                """UPDATE chat_generation_runs
                   SET status=?, finish_reason=?, error_message=?, updated_at=?, completed_at=?
                   WHERE id=?""",
                (status, finish_reason, error, completed, completed, run_id),
            )
        settled = conn.execute(
            "SELECT * FROM chat_generation_runs WHERE id=?", (run_id,)
        ).fetchone()
        final_status = str(settled["status"])
        written = dict(metadata)
        written.update(
            {
                "generationRunId": run_id,
                "generationStatus": final_status,
                "generationSeq": int(settled["last_event_seq"]),
                "generationSettled": True,
                "serverManaged": True,
            }
        )
        if final_status == "cancelled":
            written["incomplete"] = {"reason": "cancelled"}
        elif final_status == "failed":
            written["incomplete"] = {"reason": "interrupted"}
        elif settled["finish_reason"] == "length":
            written["incomplete"] = {"reason": "length"}
        conn.execute(
            "UPDATE chat_messages SET content_json=?, metadata_json=? WHERE id=?",
            (
                json.dumps(content, ensure_ascii = False),
                json.dumps(written, ensure_ascii = False),
                settled["assistant_message_id"],
            ),
        )
        _commit(conn, notify = True, run_id = run_id)
        return _run_from_row(settled)
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def discard_server_run(run_id: str, *, error: str) -> bool:
    conn = _connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute("SELECT * FROM chat_generation_runs WHERE id=?", (run_id,)).fetchone()
        if row is None:
            conn.commit()
            return False
        if row["status"] not in TERMINAL_STATUSES:
            payload = {"status": "failed", "error": error}
            _append_events_locked(conn, run_id, [("run.failed", payload)])
            completed = now_ms()
            conn.execute(
                """UPDATE chat_generation_runs
                   SET status='failed', finish_reason='error', error_message=?, updated_at=?,
                       completed_at=? WHERE id=?""",
                (error, completed, completed, run_id),
            )
        message = conn.execute(
            "SELECT id, thread_id, parent_id, content_json FROM chat_messages WHERE id=?",
            (row["assistant_message_id"],),
        ).fetchone()
        deleted = False
        if message is not None and not _has_content(_loads(message["content_json"], [])):
            conn.execute(
                "INSERT OR IGNORE INTO chat_message_tombstones (thread_id, message_id, parent_id,"
                " role) VALUES (?, ?, ?, 'assistant')",
                (message["thread_id"], message["id"], message["parent_id"]),
            )
            conn.execute("DELETE FROM chat_messages WHERE id=?", (message["id"],))
            deleted = True
        _commit(conn, notify = True, run_id = run_id)
        return deleted
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def list_server_runs(id_prefix: str) -> list[str]:
    conn = _connect()
    try:
        rows = conn.execute(
            """SELECT r.id FROM chat_generation_runs r
               JOIN chat_messages m ON m.id = r.assistant_message_id
               WHERE substr(r.id, 1, ?) = ? AND r.status IN ('cancelled', 'completed', 'failed')
                 AND m.content_json = '[]'
               ORDER BY r.created_at, r.id""",
            (len(id_prefix), id_prefix),
        ).fetchall()
        return [str(row["id"]) for row in rows]
    finally:
        conn.close()


def _has_content(content: Any) -> bool:
    return isinstance(content, list) and any(
        isinstance(part, dict)
        and (
            (part.get("type") == "text" and str(part.get("text") or "").strip())
            or part.get("type") not in (None, "text")
        )
        for part in content
    )


def list_events(
    run_id: str,
    after: int = 0,
    limit: int = 1000,
    *,
    raw: bool = False,
) -> list[dict[str, Any]]:
    """raw=True returns stored "payloadJson"; rows unsafe to splice into SSE are re-encoded."""
    conn = _connect()
    try:
        # Read before the database, so an event written in between is found there.
        live = _live_run(conn, run_id)
        shown = live.after(after) if live is not None else []
        if shown and shown[0].seq == after + 1:
            return [_shown_event(row, raw) for row in shown[:limit]]
        events = _stored_events(conn, run_id, after, limit, raw)
        if len(events) < limit:
            last = events[-1]["seq"] if events else after
            events += [_shown_event(row, raw) for row in shown if row.seq > last]
        return events[:limit]
    finally:
        conn.close()


def _shown_event(row: _EventRow, raw: bool) -> dict[str, Any]:
    payload = (
        {"payloadJson": row.payload_json} if raw else {"payload": _loads(row.payload_json, {})}
    )
    return {"seq": row.seq, "type": row.type, **payload, "createdAt": row.created}


def _stored_events(
    conn: sqlite3.Connection, run_id: str, after: int, limit: int, raw: bool
) -> list[dict[str, Any]]:
    if raw:
        query = """SELECT seq, event_type, payload_json, created_at, {} AS splice_ok
                   FROM chat_generation_events
                   WHERE run_id=? AND seq>? ORDER BY seq LIMIT ?"""
        rows = _execute_splice(conn, query, "payload_json", (run_id, after, limit)).fetchall()
        return [
            {
                "seq": int(row["seq"]),
                "type": row["event_type"],
                "payloadJson": row["payload_json"]
                if row["splice_ok"]
                else _dumps_payload(_loads(row["payload_json"], {})),
                "createdAt": int(row["created_at"]),
            }
            for row in rows
        ]
    rows = conn.execute(
        """SELECT seq, event_type, payload_json, created_at
           FROM chat_generation_events
           WHERE run_id=? AND seq>? ORDER BY seq LIMIT ?""",
        (run_id, after, limit),
    ).fetchall()
    return [
        {
            "seq": int(row["seq"]),
            "type": row["event_type"],
            "payload": _loads(row["payload_json"], {}),
            "createdAt": int(row["created_at"]),
        }
        for row in rows
    ]


def wait_for_events(
    run_id: str,
    after: int = 0,
    timeout: float = 15,
    raw: bool = False,
) -> list[dict[str, Any]]:
    read = partial(list_events, raw = True) if raw else list_events
    with _EVENTS_LOCK:
        slot = _RUN_WAITERS.get(run_id)
        if slot is None:
            slot = _RUN_WAITERS[run_id] = _RunWaiters()
        slot.parked += 1
        # Unchanged under the lock after the unlocked read = no missed wakeup.
        seen = slot.commits
    deadline = time.monotonic() + timeout
    try:
        while True:
            events = read(run_id, after)
            left = deadline - time.monotonic()
            if events or left <= 0:
                return events
            # Never read under this lock: a writer may hold a live run's lock while it wakes followers.
            with _EVENTS_LOCK:
                if slot.commits == seen:
                    slot.changed.wait(left)
                seen = slot.commits
    finally:
        with _EVENTS_LOCK:
            slot.parked -= 1
            if slot.parked == 0 and _RUN_WAITERS.get(run_id) is slot:
                del _RUN_WAITERS[run_id]


def reconcile_runs(
    *, error: str = "Unsloth restarted during generation", stale_after_ms: int | None = None
) -> list[str]:
    """Without stale_after_ms, all active runs settle, live ones included."""
    conn = _connect()
    settled: list[str] = []
    try:
        # Usually nothing to settle: look before taking the writer lock.
        if (
            stale_after_ms is not None
            and conn.execute(
                "SELECT 1 FROM chat_generation_runs "
                "WHERE status IN ('queued','running','cancelling') LIMIT 1"
            ).fetchone()
            is None
        ):
            return []
        conn.execute("BEGIN IMMEDIATE")
        completed = now_ms()
        sql = """SELECT id, status, cancel_requested FROM chat_generation_runs
                 WHERE status IN ('queued','running','cancelling')"""
        args: tuple[Any, ...] = ()
        if stale_after_ms is not None:
            sql += " AND COALESCE(progress_at, started_at, created_at) <= ?"
            args = (completed - int(stale_after_ms),)
        try:
            rows = conn.execute(sql + " ORDER BY created_at, id", args).fetchall()
        except sqlite3.OperationalError as exc:
            if not _missing_lease_columns(exc):
                raise
            # Without lease columns, started_at would reap a live run by total age.
            if stale_after_ms is not None:
                conn.rollback()
                return []
            rows = conn.execute(
                sql.replace(" AND COALESCE(progress_at, started_at, created_at) <= ?", "")
                + " ORDER BY created_at, id",
                (),
            ).fetchall()
        live_runs: list[Optional[LiveRun]] = []
        with contextlib.ExitStack() as held:
            for row in rows:
                run_id = row["id"]
                live_runs.append(held.enter_context(_holding_live(conn, run_id)))
                if str(row["status"]) == "cancelling" or bool(row["cancel_requested"]):
                    status, finish_reason, message = "cancelled", "cancelled", None
                    terminal = ("run.cancelled", {"status": status, "finishReason": finish_reason})
                else:
                    status, finish_reason, message = "failed", "interrupted", error
                    terminal = (
                        "run.failed",
                        {"status": status, "error": error, "interrupted": True},
                    )
                _append_events_locked(conn, run_id, [terminal])
                conn.execute(
                    """UPDATE chat_generation_runs
                       SET status=?, finish_reason=?, error_message=?,
                           updated_at=?, completed_at=? WHERE id=?""",
                    (status, finish_reason, message, completed, completed, run_id),
                )
                _sync_assistant_status_locked(conn, run_id, status)
                settled.append(str(run_id))
            _commit(conn, notify = bool(settled))
        for live in filter(None, live_runs):
            live.close()
        path = _database_path(conn)
        _RUNNING_HERE.difference_update((path, run_id) for run_id in settled)
        return settled
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def reconcile_orphaned_runs(error: str = "Unsloth restarted during generation") -> int:
    return len(reconcile_runs(error = error))


def _saved_in_full(conn: sqlite3.Connection, run_id: str, message_id: str) -> bool:
    row = conn.execute(
        "SELECT metadata_json FROM chat_messages WHERE id=?", (message_id,)
    ).fetchone()
    metadata = _loads(row["metadata_json"], {}) if row is not None else {}
    return (
        isinstance(metadata, dict)
        and metadata.get("generationRunId") == run_id
        and metadata.get("generationSettled") is True
    )


def _prune_run(conn: sqlite3.Connection, run_id: str, should_stop: Callable[[], bool]) -> bool:
    """Newest first, so a half-pruned run still replays the start of its reply."""
    row = conn.execute(
        """SELECT seq FROM chat_generation_events
           WHERE run_id=? AND event_type='chunk' ORDER BY seq DESC LIMIT 1""",
        (run_id,),
    ).fetchone()
    last_chunk = int(row["seq"]) if row is not None else 1
    for after in range(
        last_chunk - _PRUNE_BATCH_EVENTS, -_PRUNE_BATCH_EVENTS, -_PRUNE_BATCH_EVENTS
    ):
        if should_stop():
            return False
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(
            """DELETE FROM chat_generation_events
               WHERE run_id=? AND seq>? AND event_type='chunk'""",
            (run_id, after),
        )
        if after <= 0:
            conn.execute("DELETE FROM chat_generation_requests WHERE run_id=?", (run_id,))
            row = conn.execute(
                "SELECT request_json FROM chat_generation_runs WHERE id=?", (run_id,)
            ).fetchone()
            request = _loads(row["request_json"], {}) if row is not None else {}
            if isinstance(request, dict) and "messages" in request:
                conn.execute(
                    "UPDATE chat_generation_runs SET request_json=? WHERE id=?",
                    (_request_without_messages(request), run_id),
                )
        conn.commit()
        time.sleep(_PRUNE_PAUSE_SECONDS)
    return True


def _chats_unused() -> bool:
    """Not judged by chat timestamps: those use the browser's clock, and a long reply keeps its start time."""
    conn = _connect()
    try:
        row = conn.execute("SELECT revision FROM chat_history_revisions WHERE scope=''").fetchone()
    finally:
        conn.close()
    revision = row["revision"] if row is not None else None
    path, now = studio_db_path(), time.monotonic()
    seen, checked, unused = _chat_use.get(path, (revision, now, 0.0))
    unused = unused + min(now - checked, _PRUNE_UNUSED_STEP_SECONDS) if revision == seen else 0.0
    _chat_use[path] = (revision, now, unused)
    return unused >= _PRUNE_UNUSED_SECONDS


def prune_saved_runs(is_followed: Callable[[str], bool], should_stop: Callable[[], bool]) -> None:
    """An unsaved reply exists only in its chunks."""
    cutoff = now_ms() - _PRUNE_AFTER_MS
    conn = _connect()
    try:
        runs = conn.execute(
            """SELECT r.id, r.assistant_message_id FROM chat_generation_runs r
               WHERE EXISTS (SELECT 1 FROM chat_generation_events e
                             WHERE e.run_id=r.id AND e.event_type='chunk')
                  OR EXISTS (SELECT 1 FROM chat_generation_requests q WHERE q.run_id=r.id)"""
        ).fetchall()
        for run_id, message_id in runs:
            last = conn.execute(
                """SELECT event_type, created_at FROM chat_generation_events
                   WHERE run_id=? ORDER BY seq DESC LIMIT 1""",
                (run_id,),
            ).fetchone()
            if (
                last is None
                or last["event_type"] not in _TERMINAL_EVENTS
                or last["created_at"] > cutoff
                or is_followed(run_id)
                or not _saved_in_full(conn, run_id, message_id)
            ):
                continue
            if not _prune_run(conn, run_id, should_stop):
                return
            # Reclaim as we go: freeing many pages at once blocks writers.
            reclaim_free_space(max_rewrite_bytes = 0)
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
    # Also with nothing pruned: a rewrite is put off while any work runs.
    if not should_stop():
        reclaim_free_space(
            _PRUNE_MAX_UNUSED_REWRITE_BYTES if _chats_unused() else _PRUNE_MAX_REWRITE_BYTES
        )
