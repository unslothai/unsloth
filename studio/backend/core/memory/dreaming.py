# SPDX-License-Identifier: AGPL-3.0-only
"""Incremental, bounded memory maintenance ("dreaming").

The worker never runs a model. Two independent kinds of work exist:

* Capture: user turns admitted at save time (``memory_pending``, written by a
  SQLite trigger only while memory and automatic capture are on) are read once,
  explicit statements are extracted, and the queue row is acknowledged in the
  same transaction as the resulting writes.
* Maintenance: scopes marked dirty by record changes and records whose expiry
  is due are cleaned up: expired facts are archived, safe automatic duplicates
  are folded together. User edits, pins and conflicts are never merged.

An unchanged tick reads a few indexed rows and writes nothing.
"""

from __future__ import annotations

from functools import lru_cache
import json
import sqlite3
import threading
import time

from core.memory import extraction, store
from storage import studio_db

BATCH_THREADS = 8
BATCH_MESSAGES = 80
THREAD_CHUNK = 10
MAINTENANCE_SCOPES = 8
SCOPE_CHUNK = 80
TICK_BUDGET_SECONDS = 0.25
BUSY_TIMEOUT_MS = 50
WORKER_INTERVAL_SECONDS = 120.0
CONTINUE_SECONDS = 1.0
RETRY_SECONDS = (1, 5, 30, 120)
PLACEHOLDER_TTL_NS = 3600 * 10**9
PROVISIONAL_TTL_NS = 86400 * 10**9

_lock = threading.Lock()
_run_locks: dict[str, threading.Lock] = {}
_cursors: dict[str, int] = {}


class _Worker:
    def __init__(self) -> None:
        self.wake = threading.Event()
        self.stop = threading.Event()
        self.thread: threading.Thread | None = None


_workers: dict[str, _Worker] = {}


def _message_text(content_json) -> str:
    try:
        content = json.loads(content_json) if isinstance(content_json, str) else content_json
    except (TypeError, ValueError):
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        content = [content]
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for part in content:
        if isinstance(part, str):
            parts.append(part)
        elif isinstance(part, dict):
            text = part.get("text")
            if isinstance(text, str):
                parts.append(text)
            elif part.get("type") == "input_text" and isinstance(part.get("content"), str):
                parts.append(part["content"])
    return "\n".join(part for part in parts if part).strip()


def _thread_project(conn, thread_id: str) -> str | None:
    """Project of a live chat; None for a personal chat or an unusable one.

    SQLite errors propagate: they are not evidence that a chat is personal.
    """
    row = conn.execute(
        "SELECT t.project_id FROM chat_threads t "
        "LEFT JOIN chat_projects p ON p.id = t.project_id "
        "WHERE t.id=? AND t.archived=0 "
        "AND (t.project_id IS NULL OR (p.id IS NOT NULL AND p.archived=0))",
        (thread_id,),
    ).fetchone()
    return row[0] if row else None


def _account_key() -> str:
    from utils import account_context
    return account_context.current_account_id()


def _flags(conn) -> dict:
    """Memory switches read on the writer connection, inside its transaction."""
    rows = dict(
        conn.execute(
            "SELECT key, value_json FROM app_settings WHERE key IN "
            "('learned_memory_enabled', 'memory_auto_capture', 'memory_dreaming_enabled', "
            "'memory_active_profile')"
        ).fetchall()
    )
    try:
        profile = json.loads(rows.get("memory_active_profile") or "null")
    except ValueError:
        profile = None
    return dict(
        enabled = rows.get("learned_memory_enabled") == "true",
        auto_capture = rows.get("memory_auto_capture") == "true",
        dreaming = rows.get("memory_dreaming_enabled") == "true",
        profile = profile if isinstance(profile, str) and profile else store.DEFAULT_PROFILE,
    )


def _save_checkpoint(
    conn, thread_id: str, *, last_at: int, last_id: str | None, status: str
) -> None:
    conn.execute(
        "INSERT INTO memory_checkpoints(thread_id, last_message_at, last_message_id, updated_at, "
        "attempts, status, error) VALUES(?,?,?,?,0,?,NULL) "
        "ON CONFLICT(thread_id) DO UPDATE SET "
        "last_message_at=MAX(last_message_at, excluded.last_message_at), "
        "last_message_id=excluded.last_message_id, updated_at=excluded.updated_at, "
        "attempts=0, status=excluded.status, error=NULL",
        (thread_id, last_at, last_id, store.now_ns(), status),
    )


def _drop(conn, row) -> None:
    conn.execute("DELETE FROM memory_pending WHERE seq=?", (row["seq"],))


def _retry(conn, rows) -> None:
    stamp = store.now_ns()
    for row in rows:
        delay = RETRY_SECONDS[min(int(row["attempts"]), len(RETRY_SECONDS) - 1)]
        conn.execute(
            "UPDATE memory_pending SET attempts=attempts+1, retry_at=? WHERE seq=?",
            (stamp + delay * 10**9, row["seq"]),
        )


def _ineligible(row, thread, disabled: bool, binding, flags: dict) -> str | None:
    """Why a queued turn may no longer be captured; 'suspended' keeps it queued."""
    if not flags["enabled"] or not flags["auto_capture"]:
        return "capture_off"
    if thread is None or thread["archived"]:
        return "thread_unavailable"
    if disabled:
        return "thread_disabled"
    if thread["project_id"] != row["project_id"]:
        return "project_changed"
    if thread["project_id"] is not None and (thread["project_ok"] != 1):
        return "project_unavailable"
    if binding is not None:
        if (
            not binding["can_write"]
            or binding["profile_id"] != row["profile"]
            or int(binding["updated_at"]) != int(row["binding_version"])
        ):
            return "binding_changed"
        return None
    if int(row["binding_version"]):
        return "binding_changed"
    # An unbound turn keeps the profile it was saved under. It waits while
    # another profile is active instead of being written somewhere else.
    if row["profile"] != flags["profile"]:
        return "suspended"
    return None


def _capture_unit(conn, rows: list, counts: dict, identity) -> None:
    """Capture up to THREAD_CHUNK queued turns of one chat. In a writer transaction."""
    # Selection precedes BEGIN IMMEDIATE. A revoke, chat deletion or import
    # may have invalidated this entire batch, even if consent is back on.
    rows = [
        row
        for row in rows
        if conn.execute(
            "SELECT 1 FROM memory_pending WHERE seq=? AND ready=1", (row["seq"],)
        ).fetchone()
    ]
    if not rows:
        return
    flags = _flags(conn)
    thread_id = rows[0]["thread_id"]
    thread = conn.execute(
        "SELECT t.archived, t.project_id, p.archived = 0 AND p.memory_mode <> 'off' AS project_ok, "
        "p.memory_mode FROM chat_threads t LEFT JOIN chat_projects p ON p.id = t.project_id "
        "WHERE t.id=?",
        (thread_id,),
    ).fetchone()
    disabled = (
        conn.execute(
            "SELECT 1 FROM app_settings WHERE key=? AND value_json='true'",
            ("memory_disabled:" + thread_id,),
        ).fetchone()
        is not None
    )
    binding = conn.execute(
        "SELECT profile_id, can_write, updated_at FROM memory_bindings "
        "WHERE subject_type='thread' AND subject_id=?",
        (thread_id,),
    ).fetchone()
    scope_rows = {}
    last_at, last_id = 0, None
    for row in rows:
        reason = _ineligible(row, thread, disabled, binding, flags)
        if reason == "suspended":
            counts["deferred"] += 1
            continue
        if reason:
            _drop(conn, row)
            counts["skipped"] += 1
            continue
        message = conn.execute(
            "SELECT id, role, content_json, created_at FROM chat_messages WHERE id=? AND thread_id=?",
            (row["message_id"], thread_id),
        ).fetchone()
        if message is None or message["role"] != "user":
            _drop(conn, row)
            counts["skipped"] += 1
            continue
        text = _message_text(message["content_json"])
        operations = extraction.extract_explicit(
            text,
            project_id = row["project_id"],
            thread_id = thread_id,
            message_id = message["id"],
            profile = row["profile"],
        )
        if thread["memory_mode"] == "project_only":
            operations = [op for op in operations if op.scope == "project"]
        conn.execute("SAVEPOINT capture_turn")
        try:
            results = (
                extraction.apply_capture(
                    conn,
                    operations,
                    thread_id = thread_id,
                    text = text,
                    scope_rows = scope_rows,
                    identity = identity,
                )
                if operations
                else []
            )
        except (sqlite3.Error, store.ScopeFull):
            # Transient: keep the turn queued and retry it later, alone.
            conn.execute("ROLLBACK TO capture_turn")
            conn.execute("RELEASE capture_turn")
            scope_rows.clear()
            _retry(conn, [row])
            counts["retrying"] += 1
            continue
        conn.execute("RELEASE capture_turn")
        for result in results:
            if not result.get("ok"):
                counts["rejected"] += 1
            elif result.get("status") == "suppressed":
                counts["flagged"] += 1
            elif result.get("created"):
                counts["added"] += 1
            else:
                counts["confirmed"] += 1
        _drop(conn, row)
        counts["messages"] += 1
        if int(message["created_at"] or 0) >= last_at:
            last_at, last_id = int(message["created_at"] or 0), message["id"]
    if last_id is not None:
        _save_checkpoint(conn, thread_id, last_at = last_at, last_id = last_id, status = "done")


def _scope_parts(scope_key: str) -> tuple[str, str | None]:
    if scope_key.startswith("project:"):
        return "project", scope_key[len("project:") :]
    return "personal", None


def _expire_due(conn, scope: str, project_id: str | None, profile: str, stamp: int) -> int:
    rows = conn.execute(
        "SELECT id, key FROM memory_records WHERE scope=? AND project_id IS ? AND profile=? "
        "AND status='active' AND expires_at IS NOT NULL AND expires_at <= ? "
        "ORDER BY expires_at, id LIMIT ?",
        (scope, project_id, profile, stamp, SCOPE_CHUNK),
    ).fetchall()
    for row in rows:
        # Archived, not deleted: pins and authority stay visible in the manager.
        conn.execute(
            "UPDATE memory_records SET status='archived', updated_at=?, revision=revision+1 "
            "WHERE id=? AND status='active'",
            (stamp, row["id"]),
        )
        store._event(conn, row["id"], "expire", "dreaming", {})
    if rows and profile == store.DEFAULT_PROFILE:
        key = store._legacy_scope(scope, project_id)
        mirror = store._legacy_load(conn, key)
        if mirror is not None:
            revision, entries = mirror
            before = len(entries)
            for row in rows:
                if row["key"]:
                    entries.pop(row["key"], None)
            removed = before - len(entries)
            if removed:
                store._legacy_save(conn, key, project_id, revision + removed, entries)
    return len(rows)


_AUTOMATIC_GROUP = (
    "FROM memory_records WHERE scope=? AND project_id IS ? AND profile=? AND status='active' "
    "AND key IS NOT NULL AND pinned=0 AND provenance IN ('dreaming', 'update_memory') "
    "AND (valid_from IS NULL OR valid_from <= ?) "
    "AND (valid_to IS NULL OR valid_to > ?) AND (expires_at IS NULL OR expires_at > ?) "
    "AND NOT EXISTS (SELECT 1 FROM memory_conflicts c WHERE c.record_id = memory_records.id "
    "AND c.resolved = 0)"
)


def _dedupe(conn, scope: str, project_id: str | None, profile: str, stamp: int) -> tuple[int, bool]:
    """Fold exact automatic duplicates under one key. Returns (archived, complete).

    Only rows that agree on key, wording, category, chat and validity merge;
    distinct keys, pinned or user-authored rows and conflict incumbents never do.
    """
    params = (scope, project_id, profile, stamp, stamp, stamp)
    groups = conn.execute(
        "SELECT key, fact_hash, category, source_thread_id, valid_from, valid_to, expires_at "
        + _AUTOMATIC_GROUP
        + " GROUP BY key, fact_hash, category, source_thread_id, valid_from, valid_to, expires_at "
        "HAVING COUNT(*) > 1 LIMIT ?",
        (*params, SCOPE_CHUNK + 1),
    ).fetchall()
    archived = 0
    for group in groups[:SCOPE_CHUNK]:
        rows = conn.execute(
            "SELECT * "
            + _AUTOMATIC_GROUP
            + " AND key=? AND fact_hash=? AND category=? AND source_thread_id IS ? "
            "AND valid_from IS ? AND valid_to IS ? AND expires_at IS ? "
            "ORDER BY confidence DESC, updated_at DESC, id LIMIT ?",
            (*params, *tuple(group), SCOPE_CHUNK - archived + 1),
        ).fetchall()
        if len(rows) < 2:
            continue
        kept, losers = rows[0], rows[1:]
        evidence: list[str] = []
        for row in rows:
            try:
                evidence.extend(json.loads(row["source_message_ids"] or "[]"))
            except (TypeError, ValueError):
                continue
        conn.execute(
            "UPDATE memory_records SET source_message_ids=?, importance=?, confidence=?, "
            "confirmed_at=?, revision=revision+1 WHERE id=?",
            (
                json.dumps(list(dict.fromkeys(evidence))[:32]),
                max(float(row["importance"] or 0.0) for row in rows),
                max(float(row["confidence"] or 0.0) for row in rows),
                max(int(row["confirmed_at"] or 0) for row in rows),
                kept["id"],
            ),
        )
        for row in losers:
            # The loser keeps its own evidence; same key and text, so the
            # legacy mirror entry still describes the survivor.
            conn.execute(
                "UPDATE memory_records SET status='archived', updated_at=?, revision=revision+1 "
                "WHERE id=?",
                (stamp, row["id"]),
            )
            store._event(conn, row["id"], "dedupe", "dreaming", {"kept": kept["id"]})
            archived += 1
        if archived >= SCOPE_CHUNK:
            return archived, False
    return archived, len(groups) <= SCOPE_CHUNK


def _maintain_unit(conn, profile: str, scope_key: str, counts: dict) -> None:
    """Expire due rows and fold safe duplicates in one scope. In a writer transaction."""
    scope, project_id = _scope_parts(scope_key)
    stamp = store.now_ns()
    expired = _expire_due(conn, scope, project_id, profile, stamp)
    merged, complete = _dedupe(conn, scope, project_id, profile, stamp)
    if expired or merged:
        store._invalidate_summary(conn, scope, project_id, profile)
    counts["expired"] += expired
    counts["deduped"] += merged
    if complete and expired < SCOPE_CHUNK:
        conn.execute(
            "DELETE FROM memory_dirty WHERE profile=? AND scope_key=?", (profile, scope_key)
        )
    else:
        counts["incomplete"] += 1
    counts["scopes"] += 1


def _select_pending(conn, key: str, stamp: int) -> list:
    cursor = _cursors.get(key, 0)
    query = (
        "SELECT * FROM memory_pending WHERE ready=1 AND profile<>'' AND retry_at<=? "
        "AND seq {} ? ORDER BY seq LIMIT ?"
    )
    rows = conn.execute(query.format(">"), (stamp, cursor, BATCH_MESSAGES)).fetchall()
    if len(rows) < BATCH_MESSAGES and cursor:
        rows += conn.execute(
            query.format("<="), (stamp, cursor, BATCH_MESSAGES - len(rows))
        ).fetchall()
    if rows:
        _cursors[key] = rows[-1]["seq"] if len(rows) == BATCH_MESSAGES else 0
    by_thread: dict[str, list] = {}
    for row in rows:
        if row["thread_id"] in by_thread or len(by_thread) < BATCH_THREADS:
            by_thread.setdefault(row["thread_id"], []).append(row)
    # Round-robin chunks so one long chat cannot starve the others.
    units: list[list] = []
    offset = 0
    while any(len(items) > offset for items in by_thread.values()):
        for items in by_thread.values():
            if len(items) > offset:
                units.append(items[offset : offset + THREAD_CHUNK])
        offset += THREAD_CHUNK
    return units


def _select_scopes(conn, stamp: int) -> list[tuple[str, str]]:
    scopes: dict[tuple[str, str], None] = {}
    for row in conn.execute(
        "SELECT profile, scope, project_id FROM memory_records WHERE status='active' "
        "AND expires_at IS NOT NULL AND expires_at <= ? ORDER BY expires_at LIMIT ?",
        (stamp, SCOPE_CHUNK),
    ):
        scopes[(row["profile"], store._scope_key(row["scope"], row["project_id"]))] = None
    for row in conn.execute(
        "SELECT profile, scope_key FROM memory_dirty ORDER BY since, scope_key LIMIT ?",
        (MAINTENANCE_SCOPES,),
    ):
        scopes[(row["profile"], row["scope_key"])] = None
    return list(scopes)[:MAINTENANCE_SCOPES]


def _purge_stale_admissions(conn, stamp: int) -> None:
    stale = (stamp - PLACEHOLDER_TTL_NS, stamp - PROVISIONAL_TTL_NS)
    where = "(profile='' AND created_at < ?) OR (ready=0 AND created_at < ?)"
    if conn.execute(f"SELECT 1 FROM memory_pending WHERE {where} LIMIT 1", stale).fetchone():
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(f"DELETE FROM memory_pending WHERE {where}", stale)
        conn.commit()


def _next_wait(conn, stamp: int, settings: dict) -> float:
    """Seconds to the next future expiry or retry, capped at the idle poll."""
    due = retry = None
    if settings.get("dreaming"):
        due = conn.execute(
            "SELECT MIN(expires_at) FROM memory_records WHERE status='active' "
            "AND expires_at IS NOT NULL AND expires_at > ?",
            (stamp,),
        ).fetchone()[0]
    if settings.get("auto_capture"):
        retry = conn.execute(
            "SELECT MIN(retry_at) FROM memory_pending WHERE ready=1 AND profile<>'' "
            "AND retry_at > ?",
            (stamp,),
        ).fetchone()[0]
    wait = WORKER_INTERVAL_SECONDS
    for deadline in (due, retry):
        if deadline is not None:
            wait = min(wait, max(CONTINUE_SECONDS, (int(deadline) - stamp) / 10**9))
    return wait


def _new_counts() -> dict:
    return dict(
        threads = 0,
        messages = 0,
        added = 0,
        confirmed = 0,
        flagged = 0,
        rejected = 0,
        skipped = 0,
        deferred = 0,
        retrying = 0,
        expired = 0,
        deduped = 0,
        scopes = 0,
        incomplete = 0,
        errors = 0,
        consolidated = 0,
    )


def run_once(
    *,
    stop: threading.Event | None = None,
    scopes: list[tuple[str, str]] | None = None,
    budget_seconds: float | None = TICK_BUDGET_SECONDS,
) -> dict:
    """One bounded tick for the current account.

    ``scopes`` (profile, scope_key) requests maintenance of those scopes only,
    as "Consolidate now" does; it never captures chat history.
    """
    settings = store.settings()
    if not settings.get("enabled"):
        return dict(skipped = "memory_disabled", threads = 0)
    key = _account_key()
    with _lock:
        guard = _run_locks.setdefault(key, threading.Lock())
    if not guard.acquire(blocking = False):
        return dict(skipped = "already_running", threads = 0)
    try:
        return _run_locked(key, settings, stop, scopes, budget_seconds)
    except sqlite3.OperationalError as exc:
        # A foreground writer can also win the lock for the diagnostic
        # transaction. Committed units are durable. Resume remaining IDs soon.
        if getattr(exc, "sqlite_errorcode", None) != sqlite3.SQLITE_BUSY or scopes is not None:
            raise
        return dict(skipped = "database_busy", threads = 0, more = True, next_seconds = CONTINUE_SECONDS)
    finally:
        guard.release()


def _run_locked(key, settings, stop, manual, budget_seconds) -> dict:
    started = time.perf_counter()
    counts = _new_counts()
    if _inference_running():
        # Foreground generation first; nothing is opened or read.
        return dict(counts, yielded = True, more = True, next_seconds = 2.0, duration_ms = 0)
    conn = studio_db.get_connection()
    try:
        conn.execute(f"PRAGMA busy_timeout={BUSY_TIMEOUT_MS}")
        store.ensure_schema(conn)
        conn.commit()
        stamp = store.now_ns()
        capture = (
            []
            if manual is not None or not settings.get("auto_capture")
            else _select_pending(conn, key, stamp)
        )
        if manual is not None:
            maintenance = list(dict.fromkeys(manual))
        elif settings.get("dreaming"):
            maintenance = _select_scopes(conn, stamp)
        else:
            maintenance = []
        units = []
        # Alternate capture and maintenance so neither starves the other.
        for index in range(max(len(capture), len(maintenance))):
            if index < len(capture):
                units.append(("capture", capture[index]))
            if index < len(maintenance):
                units.append(("maintain", maintenance[index]))
        # Account-local, tick-local. Drop all text when this call returns.
        identity = lru_cache(maxsize = 4096)(extraction._fact_identity) if capture else None
        threads: set[str] = set()
        for kind, unit in units:
            if stop is not None and stop.is_set():
                counts["cancelled"] = True
                break
            if _inference_running():
                counts["yielded"] = True
                break
            if budget_seconds is not None and time.perf_counter() - started > budget_seconds:
                counts["yielded"] = True
                break
            try:
                conn.execute("BEGIN IMMEDIATE")
                committed = counts.copy()
                if kind == "capture":
                    _capture_unit(conn, unit, committed, identity)
                    threads.add(unit[0]["thread_id"])
                else:
                    flags = _flags(conn)
                    if not flags["enabled"] or (manual is None and not flags["dreaming"]):
                        conn.rollback()
                        continue
                    _maintain_unit(conn, unit[0], unit[1], committed)
                conn.commit()
                counts = committed
            except Exception:
                conn.rollback()
                counts["errors"] += 1
                if kind == "capture":
                    # Keep the turns queued; back off instead of reporting success.
                    try:
                        conn.execute("BEGIN IMMEDIATE")
                        _retry(conn, unit)
                        conn.commit()
                        counts["retrying"] += len(unit)
                    except sqlite3.Error:
                        conn.rollback()
                        counts["yielded"] = True
                        break
        counts["threads"] = len(threads)
        counts["consolidated"] = counts["expired"] + counts["deduped"]
        worked = any(
            counts[name]
            for name in (
                "messages",
                "skipped",
                "expired",
                "deduped",
                "retrying",
                "errors",
                "scopes",
            )
        )
        if worked:
            conn.execute("BEGIN IMMEDIATE")
            store.prune_events(conn)
            store._meta_set(conn, "last_dream_at", str(store.now_ns()))
            outcome = {name: value for name, value in counts.items() if isinstance(value, int)}
            store._meta_set(conn, "last_dream_outcome", json.dumps(outcome, sort_keys = True))
            conn.commit()
        _purge_stale_admissions(conn, stamp)
        full = (
            sum(len(unit) for unit in capture) >= BATCH_MESSAGES
            or len(threads) >= BATCH_THREADS
            or len(maintenance) >= MAINTENANCE_SCOPES
        )
        counts["more"] = bool(
            counts.get("yielded")
            or counts["incomplete"]
            or (worked and full)
            or (counts["messages"] and settings.get("dreaming"))
        )
        counts["next_seconds"] = (
            CONTINUE_SECONDS if counts["more"] else _next_wait(conn, stamp, settings)
        )
    finally:
        conn.close()
    counts["duration_ms"] = int((time.perf_counter() - started) * 1000)
    return counts


def manual_scopes(profile: str, project_id: str | None) -> list[tuple[str, str]]:
    scopes = [(profile, "personal")]
    if project_id:
        scopes.append((profile, "project:" + project_id))
    return scopes


def _inference_running() -> bool:
    """Yield while a foreground generation holds the archive's inference lock.

    ``conversation_archive.inference_running`` is a context manager, not a
    predicate; reading its depth avoids entering it from a background thread.
    """
    try:
        from core.rag import conversation_archive
        return int(getattr(conversation_archive, "_inference_depth", 0) or 0) > 0
    except Exception:
        return False


def maintenance_status() -> dict:
    conn = studio_db.get_connection()
    try:
        data = store.status(conn)
        meta = dict(
            conn.execute(
                "SELECT key, value FROM memory_meta WHERE key IN "
                "('last_dream_at', 'last_dream_outcome')"
            ).fetchall()
        )
        data["last_dream_at"] = int(meta["last_dream_at"]) if "last_dream_at" in meta else None
        try:
            data["last_outcome"] = json.loads(meta.get("last_dream_outcome") or "null")
        except ValueError:
            data["last_outcome"] = None
        data["worker_running"] = worker_running()
        data["settings"] = store.settings()
        return data
    finally:
        conn.close()


def worker_running() -> bool:
    state = _workers.get(_account_key())
    return bool(state and state.thread and state.thread.is_alive())


def ensure_worker() -> bool:
    """Start one dreaming worker per account, bound to that account's DB."""
    from utils import account_context

    account = account_context.current_account()
    key = account.account_id
    with _lock:
        state = _workers.get(key)
        if state is not None and state.thread is not None and state.thread.is_alive():
            state.wake.set()
            return False
        state = _Worker()
        # A new thread does not inherit the caller's ContextVar; account_thread
        # rebinds it so every studio_db path resolves to this account.
        state.thread = account_context.account_thread(
            target = _loop,
            account = account,
            args = (key, state),
            name = "memory-dreaming-" + key,
            daemon = True,
        )
        _workers[key] = state
        state.thread.start()
        return True


def resume() -> bool:
    """Run the worker exactly when this account's settings ask for it."""
    settings = store.settings()
    if settings.get("enabled") and (settings.get("auto_capture") or settings.get("dreaming")):
        ensure_worker()
        return True
    stop_worker()
    return False


def resume_accounts() -> int:
    """Boot: start workers for active accounts that already have a database."""
    from core.training.account_jobs import job_accounts
    from utils.account_context import run_as
    from utils.paths.storage_roots import studio_db_path

    started = 0
    for account in job_accounts():
        try:
            if run_as(account, studio_db_path).is_file() and run_as(account, resume):
                started += 1
        except Exception:
            continue
    return started


def resume_account(account_id: str) -> None:
    from core.training.account_jobs import job_accounts
    from utils.account_context import run_as
    for account in job_accounts():
        if account.account_id == account_id:
            try:
                run_as(account, resume)
            except Exception:
                pass


def stop_worker(account_id: str | None = None) -> None:
    key = account_id or _account_key()
    with _lock:
        state = _workers.pop(key, None)
    if state is None:
        return
    state.stop.set()
    state.wake.set()
    if state.thread is not None and state.thread.is_alive():
        state.thread.join(timeout = 2.0)


def stop_all() -> None:
    with _lock:
        keys = list(_workers)
    for key in keys:
        stop_worker(key)


def wake() -> None:
    state = _workers.get(_account_key())
    if state is not None:
        state.wake.set()


def admit_turn(thread_id, message_id):
    """Mark a saved user turn as sent for a reply, so capture may read it.

    Consent was already decided when the turn was saved. A turn seen before
    its message is saved leaves a placeholder that the save itself completes
    or discards; nothing here can admit a turn the save trigger refused.
    """
    if not thread_id or not isinstance(message_id, str) or not message_id:
        return
    settings = store.settings()
    if not (settings.get("enabled") and settings.get("auto_capture")):
        return
    try:
        conn = studio_db.get_connection()
    except (sqlite3.Error, OSError):
        return
    promoted = False
    try:
        if not store._table_exists(conn, "memory_pending"):
            return
        conn.execute("BEGIN IMMEDIATE")
        promoted = bool(
            conn.execute(
                "UPDATE memory_pending SET ready=1 WHERE message_id=? AND thread_id=? "
                "AND profile<>'' AND ready=0",
                (message_id, thread_id),
            ).rowcount
        )
        if (
            not promoted
            and conn.execute("SELECT 1 FROM chat_threads WHERE id=?", (thread_id,)).fetchone()
            and not conn.execute("SELECT 1 FROM chat_messages WHERE id=?", (message_id,)).fetchone()
        ):
            conn.execute(
                "INSERT INTO memory_pending(message_id, thread_id, profile, ready, created_at) "
                "VALUES(?,?,'',1,?) ON CONFLICT(message_id) DO NOTHING",
                (message_id, thread_id, time.time_ns()),
            )
        conn.commit()
    except sqlite3.Error:
        conn.rollback()
    finally:
        conn.close()
    if promoted:
        wake()


def _loop(key: str, state: _Worker) -> None:
    wait = 0.0
    try:
        while not state.stop.is_set():
            if wait:
                state.wake.wait(wait)
                state.wake.clear()
            if state.stop.is_set():
                break
            try:
                result = run_once(stop = state.stop)
            except Exception:
                result = {}
            if result.get("skipped") == "memory_disabled":
                wait = WORKER_INTERVAL_SECONDS
            elif result.get("skipped") == "already_running":
                wait = CONTINUE_SECONDS
            else:
                wait = float(result.get("next_seconds") or WORKER_INTERVAL_SECONDS)
    finally:
        with _lock:
            if _workers.get(key) is state:
                del _workers[key]
