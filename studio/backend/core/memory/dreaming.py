# SPDX-License-Identifier: AGPL-3.0-only
"""Resumable, bounded memory maintenance ("dreaming").

The worker never runs a model. Immediate capture comes from the existing
``update_memory`` tool; background capture only promotes explicit user
statements ("remember that ...", "I prefer ...") and then performs deterministic
deduplication, expiry and consolidation. A local model can still propose richer
operations through the same validated API, but the backend never requires one.
"""

from __future__ import annotations

import json
import threading
import time

from core.memory import extraction, store
from storage import studio_db

BATCH_THREADS = 8
BATCH_MESSAGES = 80
WORKER_INTERVAL_SECONDS = 120.0

_lock = threading.Lock()
_run_lock = threading.Lock()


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
    try:
        row = conn.execute(
            "SELECT t.project_id FROM chat_threads t "
            "LEFT JOIN chat_projects p ON p.id = t.project_id "
            "WHERE t.id=? AND t.archived=0 "
            "AND (t.project_id IS NULL OR (p.id IS NOT NULL AND p.archived=0))",
            (thread_id,),
        ).fetchone()
        return row[0] if row else None
    except Exception:
        return None


def _disabled(thread_id: str) -> bool:
    try:
        return studio_db.get_app_setting("memory_disabled:" + thread_id, False) is True
    except Exception:
        return True


def _pending_threads(conn, limit: int) -> list[dict]:
    try:
        rows = conn.execute(
            """
            SELECT t.id, t.project_id, MAX(m.created_at) AS last_at, COUNT(m.id) AS new_messages
            FROM chat_threads t
            JOIN chat_messages m ON m.thread_id = t.id
            LEFT JOIN memory_checkpoints c ON c.thread_id = t.id
            WHERE t.archived = 0
              AND m.role = 'user'
              AND (c.last_message_at IS NULL OR m.created_at > c.last_message_at)
            GROUP BY t.id
            ORDER BY last_at ASC
            LIMIT ?
            """,
            (max(1, limit),),
        ).fetchall()
        return [dict(row) for row in rows]
    except Exception:
        return []


def _checkpoint(conn, thread_id: str) -> dict:
    row = conn.execute(
        "SELECT * FROM memory_checkpoints WHERE thread_id=?", (thread_id,)
    ).fetchone()
    return dict(row) if row else dict(last_message_at = 0, last_message_id = None, attempts = 0)


def _save_checkpoint(
    conn,
    thread_id: str,
    *,
    last_at: int,
    last_id: str | None,
    status: str,
    error: str | None = None,
    attempts: int = 0,
) -> None:
    conn.execute(
        "INSERT INTO memory_checkpoints(thread_id, last_message_at, last_message_id, updated_at, "
        "attempts, status, error) VALUES(?,?,?,?,?,?,?) "
        "ON CONFLICT(thread_id) DO UPDATE SET last_message_at=excluded.last_message_at, "
        "last_message_id=excluded.last_message_id, updated_at=excluded.updated_at, "
        "attempts=excluded.attempts, status=excluded.status, error=excluded.error",
        (thread_id, last_at, last_id, store.now_ns(), attempts, status, error),
    )


def _messages_since(conn, thread_id: str, since: int, limit: int) -> list[dict]:
    try:
        rows = conn.execute(
            "SELECT id, role, content_json, created_at FROM chat_messages "
            "WHERE thread_id=? AND role='user' AND created_at > ? "
            "ORDER BY created_at ASC LIMIT ?",
            (thread_id, since, max(1, min(BATCH_MESSAGES, limit))),
        ).fetchall()
        return [dict(row) for row in rows]
    except Exception:
        return []


def process_thread(conn, thread_id: str, *, profile: str = store.DEFAULT_PROFILE) -> dict:
    checkpoint = _checkpoint(conn, thread_id)
    binding = store.get_binding(conn, subject_type = "thread", subject_id = thread_id)
    if binding and not binding.get("can_write", True):
        last = conn.execute(
            "SELECT MAX(created_at) FROM chat_messages WHERE thread_id=?", (thread_id,)
        ).fetchone()[0]
        _save_checkpoint(
            conn,
            thread_id,
            last_at = int(last or checkpoint["last_message_at"]),
            last_id = checkpoint.get("last_message_id"),
            status = "read_only",
        )
        return dict(
            thread_id = thread_id,
            messages = 0,
            added = 0,
            confirmed = 0,
            errors = 0,
            consolidated = 0,
        )
    if binding:
        profile = binding["profile_id"]
    project_id = _thread_project(conn, thread_id)
    messages = _messages_since(conn, thread_id, int(checkpoint["last_message_at"]), BATCH_MESSAGES)
    added = confirmed = errors = 0
    last_at = int(checkpoint["last_message_at"])
    last_id = checkpoint.get("last_message_id")
    for message in messages:
        text = _message_text(message["content_json"])
        operations = extraction.extract_explicit(
            text,
            project_id = project_id,
            thread_id = thread_id,
            message_id = message["id"],
            profile = profile,
        )
        if operations:
            results = extraction.apply_operations(
                conn,
                operations,
                default_project_id = project_id,
                thread_id = thread_id,
                provenance = "dreaming",
                actor = "dreaming",
            )
            for result in results:
                if not result.get("ok"):
                    errors += 1
                elif result.get("created"):
                    added += 1
                else:
                    confirmed += 1
        last_at = max(last_at, int(message["created_at"]))
        last_id = message["id"]
    consolidated = consolidate_scope(conn, scope = "personal", project_id = None, profile = profile)
    if project_id:
        consolidated += consolidate_scope(
            conn, scope = "project", project_id = project_id, profile = profile
        )
    _save_checkpoint(
        conn,
        thread_id,
        last_at = last_at,
        last_id = last_id,
        status = "done" if not errors else "done_with_errors",
        error = None if not errors else f"{errors} operations rejected",
    )
    return dict(
        thread_id = thread_id,
        messages = len(messages),
        added = added,
        confirmed = confirmed,
        errors = errors,
        consolidated = consolidated,
    )


def _active_rows(conn, scope: str, project_id: str | None, profile: str) -> list[dict]:
    return [
        dict(row)
        for row in conn.execute(
            "SELECT * FROM memory_records WHERE scope=? AND IFNULL(project_id, '')=IFNULL(?, '') "
            "AND profile=? AND status='active' ORDER BY pinned DESC, confidence DESC, updated_at DESC",
            (scope, project_id, profile),
        ).fetchall()
    ]


def consolidate_scope(
    conn,
    *,
    scope: str,
    project_id: str | None = None,
    profile: str = store.DEFAULT_PROFILE,
) -> int:
    """Expire, deduplicate and supersede within one scope. Bounded and atomic."""
    scope, project_id = store.normalize_scope(scope, project_id)
    rows = _active_rows(conn, scope, project_id, profile)
    if not rows:
        return 0
    stamp = store.now_ns()
    changed = 0
    by_hash: dict[str, dict] = {}
    for row in rows:
        expires = row.get("expires_at")
        if expires is not None and int(expires) <= stamp:
            conn.execute(
                "UPDATE memory_records SET status='archived', updated_at=?, revision=revision+1 WHERE id=?",
                (stamp, row["id"]),
            )
            store.mirror_legacy_forget(conn, {**row, "fact": None})
            store._event(conn, row["id"], "expire", "dreaming", {})
            changed += 1
            continue
        digest = row["fact_hash"]
        duplicate = by_hash.get(digest)
        if duplicate is not None:
            _merge_evidence(conn, duplicate, row)
            conn.execute(
                "UPDATE memory_records SET status='archived', updated_at=?, revision=revision+1 WHERE id=?",
                (stamp, row["id"]),
            )
            store._event(
                conn, row["id"], "dedupe", "dreaming", {"kept": duplicate["id"]}
            )
            changed += 1
            continue
        by_hash[digest] = row
    if changed:
        _refresh_summary(conn, scope, project_id, profile)
    return changed


def _merge_evidence(conn, kept: dict, duplicate: dict) -> None:
    try:
        kept_ids = json.loads(kept.get("source_message_ids") or "[]")
        other_ids = json.loads(duplicate.get("source_message_ids") or "[]")
    except (TypeError, ValueError):
        kept_ids, other_ids = [], []
    merged = list(dict.fromkeys([*kept_ids, *other_ids]))[:32]
    conn.execute(
        "UPDATE memory_records SET source_message_ids=?, importance=MAX(importance, ?), "
        "confidence=MAX(confidence, ?), confirmed_at=MAX(COALESCE(confirmed_at, 0), ?) WHERE id=?",
        (
            json.dumps(merged),
            float(duplicate.get("importance") or 0.0),
            float(duplicate.get("confidence") or 0.0),
            int(duplicate.get("confirmed_at") or 0),
            kept["id"],
        ),
    )


def _refresh_summary(conn, scope: str, project_id: str | None, profile: str) -> None:
    row = store._summary_row(conn, store._scope_key(scope, project_id), profile)
    if row is not None and row["edited"]:
        return
    generated = store.summary(conn, scope = scope, project_id = project_id, profile = profile)
    store.set_summary(
        conn,
        scope = scope,
        project_id = project_id,
        text = generated["text"],
        profile = profile,
        edited = False,
    )


def run_once(
    *,
    limit: int = BATCH_THREADS,
    force: bool = False,
    cancel: threading.Event | None = None,
    profile: str | None = None,
) -> dict:
    # ``force`` skips the dreaming/auto-capture schedule, never the master
    # switch: with memory off, nothing may be extracted or consolidated.
    if not store.settings().get("enabled"):
        return dict(skipped = "memory_disabled", threads = 0)
    if not _run_lock.acquire(blocking = False):
        return dict(skipped = "already_running", threads = 0)
    try:
        return _run_once_locked(limit = limit, force = force, cancel = cancel, profile = profile)
    finally:
        _run_lock.release()


def _run_once_locked(
    *,
    limit: int,
    force: bool,
    cancel: threading.Event | None,
    profile: str | None,
) -> dict:
    settings = store.settings()
    profile = profile or settings.get("profile") or store.DEFAULT_PROFILE
    started = time.time()
    counts = dict(threads = 0, messages = 0, added = 0, confirmed = 0, errors = 0, consolidated = 0)
    conn = studio_db.get_connection()
    try:
        store.ensure_schema(conn)
        conn.commit()
        pending = _pending_threads(conn, limit)
        for item in pending:
            if cancel is not None and cancel.is_set():
                counts["cancelled"] = True
                break
            if _inference_running():
                counts["yielded"] = True
                break
            if _disabled(item["id"]):
                _save_checkpoint(
                    conn,
                    item["id"],
                    last_at = int(item["last_at"] or 0),
                    last_id = None,
                    status = "skipped",
                )
                conn.commit()
                continue
            try:
                conn.execute("BEGIN IMMEDIATE")
                result = process_thread(conn, item["id"], profile = profile)
                conn.commit()
            except Exception as exc:
                try:
                    conn.rollback()
                except Exception:
                    pass
                try:
                    conn.execute("BEGIN IMMEDIATE")
                    _save_checkpoint(
                        conn,
                        item["id"],
                        last_at = int(item["last_at"] or 0),
                        last_id = None,
                        status = "error",
                        error = str(exc)[:240],
                        attempts = int(_checkpoint(conn, item["id"]).get("attempts") or 0) + 1,
                    )
                    conn.commit()
                except Exception:
                    try:
                        conn.rollback()
                    except Exception:
                        pass
                counts["errors"] += 1
                continue
            counts["threads"] += 1
            counts["messages"] += result["messages"]
            counts["added"] += result["added"]
            counts["confirmed"] += result["confirmed"]
            counts["errors"] += result["errors"]
            counts["consolidated"] += result["consolidated"]
        store.prune_events(conn)
        store._meta_set(conn, "last_dream_at", str(store.now_ns()))
        conn.commit()
    finally:
        conn.close()
    counts["duration_ms"] = int((time.time() - started) * 1000)
    return counts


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
        row = conn.execute(
            "SELECT value FROM memory_meta WHERE key='last_dream_at'"
        ).fetchone()
        data["last_dream_at"] = int(row[0]) if row else None
        data["worker_running"] = worker_running()
        data["settings"] = store.settings()
        return data
    finally:
        conn.close()


def worker_running() -> bool:
    from utils import account_context

    state = _workers.get(account_context.current_account_id())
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
            args = (key,),
            name = "memory-dreaming-" + key,
            daemon = True,
        )
        _workers[key] = state
        state.thread.start()
        return True


def stop_worker(account_id: str | None = None) -> None:
    from utils import account_context

    key = account_id or account_context.current_account_id()
    with _lock:
        state = _workers.pop(key, None)
    if state is None:
        return
    state.stop.set()
    state.wake.set()
    if state.thread is not None and state.thread.is_alive():
        state.thread.join(timeout = 2.0)


def wake() -> None:
    from utils import account_context

    state = _workers.get(account_context.current_account_id())
    if state is not None:
        state.wake.set()


def _loop(key: str) -> None:
    state = _workers.get(key)
    if state is None:
        return
    while not state.stop.is_set():
        state.wake.wait(WORKER_INTERVAL_SECONDS)
        state.wake.clear()
        if state.stop.is_set():
            break
        try:
            settings = store.settings()
            if not settings.get("enabled") or not (
                settings.get("dreaming") or settings.get("auto_capture")
            ):
                continue
            run_once()
        except Exception:
            continue
