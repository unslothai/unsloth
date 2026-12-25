# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Transactional state and cursor events for durable Studio chat generations."""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import sqlite3
import threading
import time
import weakref
from functools import partial
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Union

from storage.studio_db import (
    get_connection,
    insert_server_chat_message,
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


# Per run, so a commit wakes only that run's followers.
_RUN_WAITERS: dict[str, _RunWaiters] = {}
_RUN_TOMBSTONE_PREFIX = "chat-generation-run-tombstone:"
ChatGenerationEventInput = Union[tuple[str, dict[str, Any]], tuple[str, dict[str, Any], int]]

# Long enough for every connected tab to finish its replay.
_PRUNE_AFTER_MS = 60 * 60 * 1000
_PRUNE_BATCH_EVENTS = 2000
# Between batches, so a reply being streamed or saved gets the write lock.
_PRUNE_PAUSE_SECONDS = 0.01
_PRUNE_MAX_REWRITE_BYTES = 1024 * 1024 * 1024

# Progress lease columns live here rather than in _ensure_schema so the base table stays owned by
_schema_ready: set[Path] = set()
_schema_lock = threading.Lock()

# One reusable connection per (thread, account): opening one costs far more than the query.
# Keyed by account id, not resolved path, which is free (see _connect).
_pool = threading.local()


class _PoolEntry:
    """One thread's cached connection. A real object rather than a dict so it can be weak-referenced
    and so its finalizer can close the connection when the owning thread goes away."""

    __slots__ = ("key", "conn", "busy", "schema_ready", "generation", "_closer", "__weakref__")

    def __init__(self, key: str, conn: sqlite3.Connection, schema_ready: Any, generation: int):
        self.key = key
        self.conn = conn
        self.busy = True
        self.schema_ready = schema_ready
        self.generation = generation
        # Runs when the last reference goes; for short-lived threads, that is at thread-local teardown.
        self._closer = weakref.finalize(self, _close_quietly, conn, os.getpid())

    def release(self) -> None:
        """Close now, and disarm the finalizer so it cannot close it a second time."""
        self._closer()


class _Borrowed:
    """A cached connection whose ``close()`` returns it to the cache instead of closing it.

    Every caller already pairs ``_connect()`` with ``close()`` in a ``finally``, so honouring that
    contract while keeping the handle open is what keeps reuse local instead of a rewrite of
    fourteen call sites.
    """

    __slots__ = ("_conn", "_key", "_released")

    def __init__(self, conn: sqlite3.Connection, key: str) -> None:
        object.__setattr__(self, "_conn", conn)
        object.__setattr__(self, "_key", key)
        object.__setattr__(self, "_released", False)

    def close(self) -> None:
        if self._released:
            return
        object.__setattr__(self, "_released", True)
        # Before the lock: a connection left mid-transaction would leak work to the next borrower.
        reusable = True
        try:
            if self._conn.in_transaction:
                self._conn.rollback()
        except Exception:
            # Transaction still open: parking it would let the next borrower commit this caller's work.
            reusable = False
        park = False
        with _pool_lock:
            entry = getattr(_pool, "entry", None)
            if entry is not None and entry.conn is self._conn:
                if reusable and entry.generation == _pool_generation:
                    entry.busy = False
                    park = True
                else:
                    # Invalidated during this borrow or unusable after a failed rollback: release the file either way.
                    _pool.entry = None
                    _unregister_locked(entry)
        if not park:
            self._conn.close()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._conn, name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(self._conn, name, value)


# Held WEAKLY: the sweeper runs on a fresh daemon thread every 60s, so strong refs leak FDs.
# Needed so retirement can close idle handles it does not own (Windows refuses the rename).
_pool_registry: list[weakref.ref[_PoolEntry]] = []
_pool_generation = 0
_pool_lock = threading.Lock()


# Closing or freeing a handle in a forked child can block on a lock held when it forked.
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
    """Every entry still alive, dropping refs whose thread has gone. Caller holds ``_pool_lock``."""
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
    """Drops entry and dead refs; caller holds _pool_lock. Not a weakref callback: GC could fire it while the non-reentrant lock is held."""
    surviving: list[weakref.ref[_PoolEntry]] = []
    for ref in _pool_registry:
        alive = ref()
        if alive is None or alive is entry:
            continue
        surviving.append(ref)
    _pool_registry[:] = surviving


def _discard_all_pooled() -> None:
    """Closes every pooled connection, idle ones at once; one in use is closed by its borrower on return, since yanking it would fail that query."""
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
    # Tests delete each home, so a cached handle to a removed db would leak across tests.
    _discard_all_pooled()
    with _schema_lock:
        _schema_ready.clear()


def _database_path(conn: sqlite3.Connection) -> Path:
    """The file this connection opened, so polling paths do not resolve the account root twice."""
    row = conn.execute("PRAGMA database_list").fetchone()
    return Path(row[2]) if row and row[2] else studio_db_path()


def _connect() -> sqlite3.Connection:
    """Not the resolved path (tests pin zero root resolutions on a warm connect). Paired with _schema_ready: an account id alone cannot see a moved home."""
    key = current_account_id() or ""
    reuse = None
    superseded = None
    # Under the lock, or an invalidator can close this entry between the check and the busy flip.
    with _pool_lock:
        generation_before = _pool_generation
        entry = getattr(_pool, "entry", None)
        if entry is not None and entry.generation != _pool_generation:
            # Invalidated while this thread was elsewhere; _discard_all_pooled already closed it.
            _pool.entry = None
            entry = None
        if entry is not None and not entry.busy:
            if entry.key == key and entry.schema_ready is _schema_ready:
                entry.busy = True
                reuse = entry.conn
            else:
                # A different account or a moved home: the cached handle must not be reused.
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
    # Unmigrated connections are never pooled so migration retries; nested _connect gets its own, since sharing would merge two callers into one transaction.
    if entry is None and migrated:
        with _pool_lock:
            # Fenced on the generation read BEFORE preparing, or an invalidation during open is missed.
            if _pool_generation == generation_before:
                entry = _PoolEntry(key, conn, _schema_ready, generation_before)
                _pool.entry = entry
                # Drop refs from exited threads so the list does not grow without bound.
                _unregister_locked(None)
                _pool_registry.append(weakref.ref(entry))
                return _Borrowed(conn, key)
    return conn


def _prepare_connection() -> tuple[sqlite3.Connection, bool]:
    """Returns False while the lease ALTER is blocked, so the next call retries instead of skipping it."""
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
        # Writer holds the db; columns are additive, so migrate later instead of failing the read.
        conn.rollback()
    except Exception:
        conn.close()
        raise
    return conn, db_path.resolve() in _schema_ready


_SPLICE_OK_SQL = "json_valid({0}) AND instr({0}, char(10))=0 AND instr({0}, char(13))=0"


def _execute_splice(
    conn: sqlite3.Connection, query: str, column: str, params: tuple
) -> sqlite3.Cursor:
    """Run query with {} as whether column is one line of valid JSON, safe to splice into a frame."""
    global _SPLICE_OK_SQL
    try:
        return conn.execute(query.format(_SPLICE_OK_SQL.format(column)), params)
    except sqlite3.OperationalError as exc:
        # SQLite built without JSON1: re-encode every row, as the parsed read does.
        if "json_valid" not in str(exc):
            raise
        _SPLICE_OK_SQL = "0"
        return conn.execute(query.format("0"), params)


def _dumps_payload(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii = False, separators = (",", ":"))


def _loads(value: str | None, fallback: Any) -> Any:
    if value is None:
        return fallback
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return fallback


# Outside retry identity so a retried create after a DST offset change still matches.
TIMEZONE_HEADERS_FIELD = "timezone_headers"
# Server-derived API monitor and usage-receipt attribution; not a credential or part of retry identity.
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
    request_json = json.dumps(
        request_payload,
        sort_keys = True,
        separators = (",", ":"),
        ensure_ascii = False,
    )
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
    identity = json.dumps(
        identity,
        sort_keys = True,
        separators = (",", ":"),
        ensure_ascii = False,
    )
    return request_json, hashlib.sha256(identity.encode("utf-8")).hexdigest()


def _run_fields(row: sqlite3.Row, request_payload: Any) -> dict[str, Any]:
    return {
        "id": row["id"],
        "threadId": row["thread_id"],
        "userMessageId": row["user_message_id"],
        "assistantMessageId": row["assistant_message_id"],
        "requestHash": row["request_hash"],
        "requestPayload": request_payload,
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


# A run from an older version holds the whole request in its own row.
_REQUEST_JSON_SQL = "COALESCE(q.request_json, r.request_json)"
_RUNS_SQL = "chat_generation_runs r LEFT JOIN chat_generation_requests q ON q.run_id=r.id"
# Ahead of r.*, which has it without the messages: a lookup by name takes the first match.
_SELECT_RUN = f"SELECT {_REQUEST_JSON_SQL} AS request_json, r.* FROM {_RUNS_SQL}"


def _request_without_messages(request: dict[str, Any]) -> str:
    return _dumps_payload({key: value for key, value in request.items() if key != "messages"})


def _run_from_row(row: sqlite3.Row) -> dict[str, Any]:
    return _run_fields(row, _loads(row["request_json"], {}))


def _run_json_from_row(row: sqlite3.Row) -> str:
    """json.dumps(_run_from_row(row), ensure_ascii=False, separators=(",", ":")) without parsing
    request_json: canonical_request's output is a fixed point of loads then dumps with these options."""
    fields = _run_fields(row, None)
    keys = list(fields)
    split = keys.index("requestPayload")
    head, tail = (
        json.dumps(
            {key: fields[key] for key in part},
            ensure_ascii = False,
            separators = (",", ":"),
        )
        for part in (keys[:split], keys[split + 1 :])
    )
    return f'{head[:-1]},"requestPayload":{row["request_json"]},{tail[1:]}'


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
    # SQL NULL means no write from this run. The JSON value null records a cleared workspace.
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


def _append_events_locked(
    conn: sqlite3.Connection, run_id: str, events: Iterable[ChatGenerationEventInput]
) -> list[int]:
    row = conn.execute(
        "SELECT last_event_seq FROM chat_generation_runs WHERE id=?",
        (run_id,),
    ).fetchone()
    if row is None:
        raise KeyError(run_id)
    seq = int(row["last_event_seq"])
    batch_created = now_ms()
    sequences: list[int] = []
    for event in events:
        event_type, payload = event[:2]
        created = event[2] if len(event) == 3 else batch_created
        seq += 1
        conn.execute(
            """INSERT INTO chat_generation_events
               (run_id, seq, event_type, payload_json, created_at)
               VALUES (?, ?, ?, ?, ?)""",
            (
                run_id,
                seq,
                event_type,
                # The events route splices this text into SSE frames as is, so it must stay its encoding.
                _dumps_payload(payload),
                created,
            ),
        )
        sequences.append(seq)
        tool_event = payload.get("_toolEvent") if event_type == "chunk" else None
        if isinstance(tool_event, dict) and tool_event.get("provider_type") == "anthropic":
            _apply_anthropic_workspace_event(conn, run_id, tool_event)
    if sequences:
        conn.execute(
            "UPDATE chat_generation_runs SET last_event_seq=?, updated_at=? WHERE id=?",
            (seq, batch_created, run_id),
        )
    return sequences


def _missing_lease_columns(exc: sqlite3.OperationalError) -> bool:
    """Lets pre-migration behaviour run while the lease ALTER is blocked, not abort with no such column."""
    message = str(exc).lower()
    return "no such column" in message and (
        "progress_at" in message or "progress_tokens" in message
    )


def _touch_progress_locked(conn: sqlite3.Connection, run_id: str, tokens: int) -> None:
    """Stamps progress per flush, monotonic: progress_at is MAX(stored, now) so a clock step back cannot age a live run; updated_at also moves."""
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
        # Migration pending: the run ages out on started_at/created_at, as the sweep falls back to.
        if not _missing_lease_columns(exc):
            raise


def _commit(
    conn: sqlite3.Connection,
    *,
    notify: bool = False,
    run_id: str | None = None,
) -> None:
    """notify wakes run_id's waiters, or every waiter when run_id is None."""
    conn.commit()
    if notify:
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
        if row["finish_reason"] == "length":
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
) -> tuple[dict[str, Any], bool]:
    """``roleplay`` is the character turn stored on the reply's ``metadata.roleplay``."""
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
            return _run_from_row(existing), False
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
        return _run_from_row(row) if row is not None else None
    finally:
        conn.close()


def get_run_state(run_id: str) -> dict[str, Any] | None:
    """Status, lastEventSeq and updatedAt of get_run's row, without reading or parsing request_json."""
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
            "lastEventSeq": int(row["last_event_seq"]),
            "updatedAt": int(row["updated_at"]),
        }
    finally:
        conn.close()


def get_run_frame(run_id: str) -> tuple[dict[str, Any], str] | None:
    """get_run_state fields plus get_run row as compact JSON text, without parsing request_json; an
    invalid request_json is re-encoded so the route never splices unparseable or frame-splitting
    text."""
    conn = _connect()
    try:
        row = _execute_splice(
            conn,
            f"SELECT {_REQUEST_JSON_SQL} AS request_json, r.*, {{}} AS splice_ok"
            f" FROM {_RUNS_SQL} WHERE id=?",
            _REQUEST_JSON_SQL,
            (run_id,),
        ).fetchone()
        if row is None:
            return None
        state = {
            "status": row["status"],
            "lastEventSeq": int(row["last_event_seq"]),
            "updatedAt": int(row["updated_at"]),
        }
        if row["splice_ok"]:
            return state, _run_json_from_row(row)
        return state, json.dumps(_run_from_row(row), ensure_ascii = False, separators = (",", ":"))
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
    """Return one fenced producer snapshot and its owner from the same row read."""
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
    """Covers loads and downloads before the first token, which would otherwise age out and be reaped."""
    conn = _connect()
    try:
        _touch_progress_locked(conn, run_id, 0)
        conn.commit()
    finally:
        conn.close()


def get_progress(run_id: str) -> tuple[int | None, int] | None:
    """(last progress timestamp, tokens streamed) for one run, or None if unknown."""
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
        return [_run_from_row(row) for row in rows]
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
        sequences = _append_events_locked(conn, run_id, batch)
        # Also the lease renewal: output reaching the db is what this sweep counts as progress.
        _touch_progress_locked(conn, run_id, sum(1 for event in batch if event[0] == "chunk"))
        _commit(conn, notify = True, run_id = run_id)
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
        # A terminal run may still owe a research bind; that bind checks cancel_requested under its lock.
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
            return _run_from_row(row)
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
            _append_events_locked(conn, run_id, [("run.cancelling", {"status": "cancelling"})])
            _sync_assistant_status_locked(conn, run_id, "cancelling")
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
) -> dict[str, Any] | None:
    if status not in TERMINAL_STATUSES:
        raise ValueError(f"Invalid terminal status: {status}")
    conn = _connect()
    try:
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
        _sync_assistant_status_locked(conn, run_id, status, quote_cut)
        updated = conn.execute(
            f"{_SELECT_RUN} WHERE id=?",
            (run_id,),
        ).fetchone()
        _commit(conn, notify = True, run_id = run_id)
        return _run_from_row(updated)
    except Exception:
        conn.rollback()
        raise
    finally:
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
    """raw=True returns the stored text as "payloadJson": it is already _dumps_payload output, the SSE
    route's encoding. Rows that are not one line of valid JSON (corrupt, hand edited, NaN) are
    re-encoded so the route never splices text the client cannot parse or that splits the frame."""
    conn = _connect()
    try:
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
    finally:
        conn.close()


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
    try:
        events = read(run_id, after)
        if events:
            return events
        with _EVENTS_LOCK:
            if slot.commits != seen:
                events = read(run_id, after)
                if events:
                    return events
            slot.changed.wait(timeout)
        return read(run_id, after)
    finally:
        with _EVENTS_LOCK:
            slot.parked -= 1
            if slot.parked == 0 and _RUN_WAITERS.get(run_id) is slot:
                del _RUN_WAITERS[run_id]


def reconcile_runs(
    *, error: str = "Unsloth restarted during generation", stale_after_ms: int | None = None
) -> list[str]:
    """Without stale_after_ms all active runs settle, else only stale-lease runs; partial output survives since content and event log are never rewritten."""
    conn = _connect()
    settled: list[str] = []
    try:
        conn.execute("BEGIN IMMEDIATE")
        completed = now_ms()
        sql = """SELECT id, status, cancel_requested FROM chat_generation_runs
                 WHERE status IN ('queued','running','cancelling')"""
        args: tuple[Any, ...] = ()
        if stale_after_ms is not None:
            # Fall back to started_at/created_at so a producer wedged before its first token ages out.
            sql += " AND COALESCE(progress_at, started_at, created_at) <= ?"
            args = (completed - int(stale_after_ms),)
        try:
            rows = conn.execute(sql + " ORDER BY created_at, id", args).fetchall()
        except sqlite3.OperationalError as exc:
            if not _missing_lease_columns(exc):
                raise
            # Without lease columns, falling back to started_at would reap a live run by total age.
            if stale_after_ms is not None:
                conn.rollback()
                return []
            rows = conn.execute(
                sql.replace(" AND COALESCE(progress_at, started_at, created_at) <= ?", "")
                + " ORDER BY created_at, id",
                (),
            ).fetchall()
        for row in rows:
            run_id = row["id"]
            # A recorded Stop is settled as cancelled, not reported as a backend failure.
            if str(row["status"]) == "cancelling" or bool(row["cancel_requested"]):
                status, finish_reason, message = "cancelled", "cancelled", None
                terminal = ("run.cancelled", {"status": status, "finishReason": finish_reason})
            else:
                status, finish_reason, message = "failed", "interrupted", error
                terminal = ("run.failed", {"status": status, "error": error, "interrupted": True})
            _append_events_locked(conn, run_id, [terminal])
            conn.execute(
                """UPDATE chat_generation_runs
                   SET status=?, finish_reason=?, error_message=?,
                       updated_at=?, completed_at=? WHERE id=?""",
                (status, finish_reason, message, completed, completed, run_id),
            )
            # Marks the assistant message incomplete, which releases the frontend's generating state.
            _sync_assistant_status_locked(conn, run_id, status)
            settled.append(str(run_id))
        _commit(conn, notify = bool(settled))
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
    """Newest first, so a run left half done still replays as the start of its reply."""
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


def prune_saved_runs(is_followed: Callable[[str], bool], should_stop: Callable[[], bool]) -> None:
    """Drop the chunks and sent messages of finished runs whose reply is saved; other events stay.
    An unsaved reply exists only in its chunks."""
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
            # As it goes: giving back a long list of free pages at once blocks writers for seconds.
            reclaim_free_space(max_rewrite_bytes = 0)
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
    # Also with nothing pruned: a rewrite is put off while any work runs.
    if not should_stop():
        reclaim_free_space(_PRUNE_MAX_REWRITE_BYTES)
