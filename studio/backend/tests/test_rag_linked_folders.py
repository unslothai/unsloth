# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Focused linked-folder reconciliation tests; embeddings are always stubbed."""

from __future__ import annotations

import asyncio
import io
import os
import sqlite3
import threading
import time
from contextlib import closing, contextmanager
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.rag import embeddings, folder_sync, ingestion, store
from storage import rag_db
from utils.paths import rag_db_path


def _shared_setup_1(conn, folder):
    after = dict(
        conn.execute(
            "SELECT * FROM linked_folder_files WHERE folder_id=?", (folder["id"],)
        ).fetchone()
    )
    return after


def _shared_setup_2(monkeypatch):
    monkeypatch.setattr(
        folder_sync.ingestion,
        "start_ingestion",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("embed unavailable")),
    )


def _shared_setup_3(rag_home):
    source, folder = _folder(rag_home)
    (source / "keep.txt").write_text("durable keeper", encoding = "utf-8")
    (source / "doomed.txt").write_text("removable words", encoding = "utf-8")
    assert _run(folder["id"])["status"] == "completed"

    (source / "doomed.txt").unlink()
    return folder, source


def _shared_setup_4():
    from routes import rag as rag_routes
    with _connection() as conn:
        store.create_kb(conn, name = "Knowledge", kb_id = "knowledge")
    # Only the module escapes: `_connection` is a `closing(...)`, so `conn` is shut.
    return rag_routes


def _shared_setup_5(rag_home):
    from core.rag import job_leases

    _, folder = _folder(rag_home)
    job_id = folder_sync.request_sync(folder["id"])
    return folder, job_id, job_leases


def _shared_setup_6(payload, snapshot):
    try:
        assert Path(snapshot).read_bytes() == payload
    finally:
        folder_sync._remove_snapshot(snapshot)


requires_sqlite_vec = pytest.mark.skipif(
    not rag_db.RAG_AVAILABLE, reason = "sqlite-vec is not installed"
)


def _run(folder_id: str, *, rebuild: bool = False) -> dict:
    job_id = folder_sync.request_sync(folder_id, rebuild = rebuild)
    folder_sync.reconcile_folder(job_id)
    return folder_sync.get_job(job_id)


def _folder(rag_home: Path, scope_type: str = "knowledge_base"):
    source = rag_home / "source"
    source.mkdir()
    row = folder_sync.create_folder(
        scope_type = scope_type,
        scope_id = "scope-1",
        path = str(source),
        name = "Docs",
    )
    return source, row


def _connection(*, metadata: bool = False):
    connect = rag_db.get_metadata_connection if metadata else rag_db.get_connection
    return closing(connect())


def _row(sql: str, params = ()) -> dict | None:
    with _connection() as conn:
        row = conn.execute(sql, params).fetchone()
    return dict(row) if row else None


@requires_sqlite_vec
def test_requested_cancel_is_terminal_without_an_error_or_successor(rag_home):
    _, folder = _folder(rag_home)
    job_id = folder_sync.request_sync(folder["id"])
    with _connection() as conn:
        conn.execute(
            "UPDATE linked_folder_sync_jobs SET successor_kind='rebuild' WHERE id=?", (job_id,)
        )
        conn.commit()
    folder_sync.request_cancel(folder["id"])
    try:
        folder_sync.reconcile_folder(job_id)
    finally:
        folder_sync.clear_cancel(folder["id"])

    job = folder_sync.get_job(job_id)
    assert job["status"] == "cancelled"
    assert job["stage"] == "cancelled"
    assert job["error"] is None
    assert job["completed_at"] is not None
    assert job["successor_kind"] is None
    assert folder_sync.get_folder(folder["id"])["last_error"] is None
    assert _row("SELECT 1 FROM rag_job_leases WHERE job_id=?", (job_id,)) is None
    folder_sync._queue_successor(job_id)
    folder_sync._recover_startup_state()
    assert folder_sync._next_job() is None
    assert folder_sync.get_job(job_id)["status"] == "cancelled"


@requires_sqlite_vec
def test_unlink_records_cancellation_before_removing_job_rows(rag_home, monkeypatch):
    _, folder = _folder(rag_home)
    job_id = folder_sync.request_sync(folder["id"])
    seen = []
    delete = folder_sync._delete_retired_folder

    def inspect_retired(folder_id):
        seen.append(folder_sync.get_job(job_id))
        return delete(folder_id)

    monkeypatch.setattr(folder_sync, "_delete_retired_folder", inspect_retired)
    assert folder_sync.delete_folder(folder["id"], remove_index = False)
    assert seen[0]["status"] == "cancelled"
    assert seen[0]["stage"] == "cancelled"
    assert seen[0]["error"] is None
    assert folder_sync.get_job(job_id) is None


@requires_sqlite_vec
def test_cancelled_folder_job_stream_ends(rag_home, monkeypatch):
    _, folder = _folder(rag_home)
    job_id = folder_sync.request_sync(folder["id"])
    folder_sync._set_job(
        job_id, status = "cancelled", stage = "cancelled", completed_at = folder_sync._now()
    )

    def unexpected_poll(_seconds):
        pytest.fail("a cancelled job must end its event stream without another poll")

    monkeypatch.setattr(folder_sync.time, "sleep", unexpected_poll)
    assert [event["status"] for event in folder_sync.job_events(job_id)] == ["cancelled"]


@requires_sqlite_vec
def test_cancelled_folder_history_is_pruned(rag_home, monkeypatch):
    _, folder = _folder(rag_home)
    job_id = folder_sync.request_sync(folder["id"])
    folder_sync._set_job(job_id, status = "cancelled", completed_at = folder_sync._now())
    monkeypatch.setattr(folder_sync.config, "FOLDER_JOB_HISTORY_LIMIT", 0)
    with _connection() as conn:
        folder_sync._prune_terminal_jobs(conn)
    assert folder_sync.get_job(job_id) is None


@requires_sqlite_vec
def test_cancelled_folder_sse_is_a_cancellation_frame(rag_home):
    import json
    from routes import rag as rag_routes

    _, folder = _folder(rag_home)
    job_id = folder_sync.request_sync(folder["id"])
    folder_sync._set_job(job_id, status = "cancelled", stage = "cancelled")
    response = rag_routes.folder_job_events(job_id, subject = "test")

    async def first_frame():
        iterator = response.body_iterator
        try:
            return await anext(iterator)
        finally:
            await iterator.aclose()

    frame = json.loads(asyncio.run(first_frame()).removeprefix("data: "))
    assert frame["type"] == "cancelled"
    assert frame["status"] == "cancelled"
    assert frame["error"] is None


@requires_sqlite_vec
def test_cancel_during_embedding_preserves_indexed_documents(
    rag_home, stub_embeddings, monkeypatch, caplog
):
    import logging

    caplog.set_level(logging.INFO, logger = "core.rag.ingestion")
    source, folder = _folder(rag_home)
    (source / "keep.txt").write_text("durable keeper", encoding = "utf-8")
    assert _run(folder["id"])["status"] == "completed"
    kept_id = _mapping(folder)["document_id"]
    (source / "new.txt").write_text("new words to cancel", encoding = "utf-8")
    real_encode = embeddings.encode
    pruned_jobs = []
    delete_job = ingestion.delete_terminal_job

    def cancel_in_embed(texts, **kwargs):
        folder_sync.request_cancel(folder["id"])
        return real_encode(texts, **kwargs)

    def inspect_pruned_job(job_id):
        pruned_jobs.append(ingestion.get_job_status(job_id))
        return delete_job(job_id)

    monkeypatch.setattr(embeddings, "encode", cancel_in_embed)
    monkeypatch.setattr(ingestion, "delete_terminal_job", inspect_pruned_job)
    try:
        job = _run(folder["id"])
    finally:
        folder_sync.clear_cancel(folder["id"])
    assert job["status"] == "cancelled"
    assert job["error"] is None
    assert pruned_jobs and all(row["status"] == "cancelled" for row in pruned_jobs)
    assert all(row["error"] is None for row in pruned_jobs)
    assert "lease was reclaimed" not in caplog.text
    assert _row("SELECT 1 FROM ingestion_jobs") is None
    assert _row("SELECT 1 FROM rag_job_leases") is None
    assert folder_sync.delete_folder(folder["id"], remove_index = False)
    with _connection() as conn:
        kept = store.get_document(conn, kept_id)
        assert kept["status"] == "completed"
        assert kept["linked_folder_id"] is None
        assert store.search_lexical(conn, folder["scope"], "durable", 5)


@requires_sqlite_vec
def test_cancelled_ingestion_job_can_be_pruned(rag_home):
    with _connection() as conn:
        document_id = store.create_document(
            conn, scope = "kb:scope-1", filename = "cancelled.txt", sha256 = "cancelled"
        )
        job_id = ingestion._new_job(conn, document_id, "kb:scope-1", status = "cancelled")
    assert ingestion.delete_terminal_job(job_id)
    assert ingestion.get_job_status(job_id) is None


def _mapping(folder: dict) -> dict | None:
    return _row("SELECT * FROM linked_folder_files WHERE folder_id=?", (folder["id"],))


def _rowids(folder: dict):
    return folder_sync._ScopeRowids(folder["scope"], 1)


def _identity_mismatch(loaded: tuple, expected: tuple, stored: tuple) -> str:
    """Name the half that diverged: a bare tuple comparison hides which id is wrong."""
    parts = [
        f"{label}: loaded {got!r} != expected {want!r} (column held {raw!r})"
        for label, got, want, raw in zip(("device", "inode"), loaded, expected, stored)
        if got != want
    ]
    return "; ".join(parts) or f"identity {loaded!r} != {expected!r}"


class _CommitFails:
    """A connection whose commit always fails, to exercise rollback ordering."""

    def __init__(self, conn):
        self._conn = conn

    def __getattr__(self, name):
        return getattr(self._conn, name)

    def commit(self):
        raise sqlite3.OperationalError("database is locked")


@requires_sqlite_vec
def test_startup_preserves_foreign_leased_work_until_its_lease_expires(rag_home):
    from core.rag import ingestion, job_leases

    _, folder = _folder(rag_home)
    sync_job = folder_sync.request_sync(folder["id"])
    with _connection() as conn:
        document_id = store.create_document(
            conn,
            scope = folder["scope"],
            filename = "in-flight.txt",
            sha256 = "foreign",
            linked_folder_id = folder["id"],
            linked_relative_path = "in-flight.txt",
        )
        ingestion_job = ingestion._new_job(conn, document_id, folder["scope"])
        conn.execute("UPDATE linked_folder_sync_jobs SET status='running' WHERE id=?", (sync_job,))
        conn.execute(
            "UPDATE rag_job_leases SET owner_id='foreign', expires_at='9999-12-31' "
            "WHERE kind=? AND job_id=?",
            (job_leases.INGESTION, ingestion_job),
        )
        conn.execute(
            "INSERT INTO rag_job_leases(kind, job_id, owner_id, expires_at) "
            "VALUES(?,?,'foreign','9999-12-31')",
            (job_leases.FOLDER_SYNC, sync_job),
        )
        conn.commit()

    folder_sync._recover_startup_state()
    assert folder_sync.get_job(sync_job)["status"] == "running"
    assert folder_sync._claim_job(sync_job) is None
    with _connection() as conn:
        assert store.get_document(conn, document_id) is not None
        conn.execute(
            "DELETE FROM rag_job_leases WHERE kind=? AND job_id=?",
            (job_leases.INGESTION, ingestion_job),
        )
        conn.commit()

    folder_sync._recover_startup_state()
    with _connection() as conn:
        assert store.get_document(conn, document_id) is not None
        conn.execute("UPDATE rag_job_leases SET expires_at='2000-01-01'")
        conn.commit()

    folder_sync._recover_startup_state()
    assert folder_sync.get_job(sync_job)["status"] == "pending"
    with _connection() as conn:
        assert store.get_document(conn, document_id) is None


@requires_sqlite_vec
def test_failed_replacement_commit_keeps_the_prior_snapshot_readable(
    rag_home, stub_embeddings, monkeypatch
):
    """A rollback restores the old document, so its source must still be on disk."""
    source, folder = _folder(rag_home)
    path = source / "notes.txt"
    path.write_text("first searchable text", encoding = "utf-8")
    assert _run(folder["id"])["status"] == "completed"
    before = _mapping(folder)
    with _connection() as conn:
        stored_path = store.get_document(conn, before["document_id"])["stored_path"]

    path.write_text("second searchable text", encoding = "utf-8")
    with _connection() as conn:
        replacement = store.create_document(
            conn, scope = folder["scope"], filename = "notes.txt", sha256 = "second"
        )
    stat = path.stat()
    metadata = {
        "path": str(path),
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "device": stat.st_dev,
        "inode": stat.st_ino,
    }

    real_connection = folder_sync.rag_db.get_connection
    with monkeypatch.context() as patched:
        patched.setattr(
            folder_sync.rag_db, "get_connection", lambda: _CommitFails(real_connection())
        )
        with pytest.raises(sqlite3.OperationalError):
            folder_sync._install_mapping(
                folder, "notes.txt", metadata, replacement, "second", _rowids(folder)
            )

    assert _mapping(folder)["document_id"] == before["document_id"]
    assert os.path.isfile(stored_path)
    with _connection() as conn:
        assert store.search_lexical(conn, folder["scope"], "first", 5)


@requires_sqlite_vec
def test_failed_deletion_commit_keeps_the_snapshot_readable(rag_home, stub_embeddings, monkeypatch):
    """An auto_sync=0 folder may not reconcile again for a long time."""
    source, folder = _folder(rag_home)
    path = source / "notes.txt"
    path.write_text("only searchable text", encoding = "utf-8")
    assert _run(folder["id"])["status"] == "completed"
    before = _mapping(folder)
    with _connection() as conn:
        stored_path = store.get_document(conn, before["document_id"])["stored_path"]

    real_connection = folder_sync.rag_db.get_connection
    with monkeypatch.context() as patched:
        patched.setattr(
            folder_sync.rag_db, "get_connection", lambda: _CommitFails(real_connection())
        )
        with pytest.raises(sqlite3.OperationalError):
            folder_sync._delete_mapping(folder["id"], "notes.txt", _rowids(folder))

    assert _mapping(folder)["document_id"] == before["document_id"]
    assert os.path.isfile(stored_path)
    with _connection() as conn:
        assert store.search_lexical(conn, folder["scope"], "searchable", 5)


@requires_sqlite_vec
def test_skipped_reconciliation_releases_a_claim_the_queue_already_activated(rag_home):
    """Otherwise the heartbeat renews it forever and the unlink never returns."""
    folder, job_id, job_leases = _shared_setup_5(rag_home)
    assert folder_sync._claim_job(job_id) == (job_id, folder["id"])
    with _connection() as conn:
        assert job_leases.owned_by_this_process(conn, job_leases.FOLDER_SYNC, job_id)
        conn.execute("UPDATE linked_folder_sync_jobs SET status='failed' WHERE id=?", (job_id,))
        conn.commit()

    folder_sync.reconcile_folder(job_id)

    assert (
        _row(
            "SELECT 1 FROM rag_job_leases WHERE kind=? AND job_id=?",
            (job_leases.FOLDER_SYNC, job_id),
        )
        is None
    )


@requires_sqlite_vec
def test_unlink_completes_when_the_queue_claimed_the_job_first(rag_home):
    _, folder = _folder(rag_home)
    job_id = folder_sync.request_sync(folder["id"])
    assert folder_sync._claim_job(job_id) == (job_id, folder["id"])

    unlinked = []
    worker = threading.Thread(
        target = lambda: unlinked.append(folder_sync.delete_folder(folder["id"])),
        daemon = True,
    )
    worker.start()
    time.sleep(0.1)
    folder_sync.reconcile_folder(job_id)
    worker.join(timeout = 10)

    assert not worker.is_alive(), "unlink is still waiting on a leaked claim"
    assert unlinked == [True]


def test_worker_retries_after_a_failed_queue_selection(monkeypatch):
    stop = threading.Event()
    attempts = []

    def flaky_next_job():
        attempts.append(1)
        if len(attempts) == 1:
            raise sqlite3.OperationalError("database is locked")
        stop.set()
        return None

    monkeypatch.setattr(folder_sync, "_recover_startup_state", lambda: None)
    monkeypatch.setattr(folder_sync, "_enqueue_periodic", lambda: None)
    monkeypatch.setattr(folder_sync, "_next_job", flaky_next_job)

    try:
        folder_sync._worker(stop)
    finally:
        del folder_sync._worker_state.stop_event

    assert len(attempts) == 2


@requires_sqlite_vec
def test_periodic_scheduling_reaps_orphans_a_survivor_never_saw_at_startup(rag_home):
    """The survivor's own startup pass ran before the other backend crashed."""
    from core.rag import ingestion, job_leases

    _, folder = _folder(rag_home)
    folder_sync._recover_startup_state()
    with _connection() as conn:
        document_id = store.create_document(
            conn,
            scope = folder["scope"],
            filename = "orphan.txt",
            sha256 = "orphan",
            linked_folder_id = folder["id"],
            linked_relative_path = "orphan.txt",
        )
        ingestion_job = ingestion._new_job(conn, document_id, folder["scope"])
        conn.execute(
            "UPDATE rag_job_leases SET owner_id='crashed', expires_at='2000-01-01' "
            "WHERE kind=? AND job_id=?",
            (job_leases.INGESTION, ingestion_job),
        )
        conn.commit()

    folder_sync._enqueue_periodic()

    with _connection() as conn:
        assert store.get_document(conn, document_id) is None
        assert (
            conn.execute("SELECT 1 FROM ingestion_jobs WHERE id=?", (ingestion_job,)).fetchone()
            is None
        )


@requires_sqlite_vec
def test_normal_scheduling_reclaims_an_expired_running_job(rag_home):
    folder, job_id, job_leases = _shared_setup_5(rag_home)
    with _connection() as conn:
        conn.execute("UPDATE linked_folder_sync_jobs SET status='running' WHERE id=?", (job_id,))
        conn.execute(
            "INSERT INTO rag_job_leases(kind, job_id, owner_id, expires_at) "
            "VALUES(?,?,'foreign','2000-01-01')",
            (job_leases.FOLDER_SYNC, job_id),
        )
        conn.commit()

    try:
        assert folder_sync._next_job() == (job_id, folder["id"])
    finally:
        job_leases.release(job_leases.FOLDER_SYNC, job_id)


@requires_sqlite_vec
def test_reconcile_add_rename_delete_and_skip_unsupported_and_symlinks(rag_home, stub_embeddings):
    source, folder = _folder(rag_home)
    (source / "notes.txt").write_text("alpha original", encoding = "utf-8")
    (source / "ignored.exe").write_text("alpha ignored", encoding = "utf-8")
    outside = rag_home / "outside.txt"
    outside.write_text("alpha outside", encoding = "utf-8")
    try:
        (source / "escape.txt").symlink_to(outside)
    except OSError:
        pass

    first = _run(folder["id"])
    assert first["status"] == "completed"
    assert first["discovered"] == 1
    with _connection() as conn:
        mapping = dict(
            conn.execute(
                "SELECT * FROM linked_folder_files WHERE folder_id=?", (folder["id"],)
            ).fetchone()
        )
        document = store.get_document(conn, mapping["document_id"])
        assert mapping["relative_path"] == "notes.txt"
        assert os.path.realpath(document["stored_path"]) != os.path.realpath(source / "notes.txt")
        assert store.search_lexical(conn, folder["scope"], "original", 5)
        assert conn.execute("SELECT COUNT(*) FROM ingestion_jobs").fetchone()[0] == 0
        from routes.rag import _doc_view

        assert _doc_view(document)["managed"] is True

    old_document_id = mapping["document_id"]
    (source / "notes.txt").rename(source / "renamed.txt")
    renamed = _run(folder["id"])
    assert renamed["renamed"] == 1
    with _connection() as conn:
        row = conn.execute(
            "SELECT * FROM linked_folder_files WHERE folder_id=?", (folder["id"],)
        ).fetchone()
        assert row["relative_path"] == "renamed.txt"
        assert row["document_id"] == old_document_id

    (source / "renamed.txt").unlink()
    deleted = _run(folder["id"])
    assert deleted["deleted"] == 1
    with _connection() as conn:
        assert store.get_document(conn, old_document_id) is None
        assert (
            conn.execute(
                "SELECT 1 FROM linked_folder_files WHERE folder_id=?", (folder["id"],)
            ).fetchone()
            is None
        )


@pytest.mark.parametrize("relative", [".obsidian", "notes/.obsidian", ".cache"])
def test_scan_does_not_enter_dot_directories(tmp_path, monkeypatch, relative):
    source = tmp_path / "vault"
    hidden = source / relative
    (hidden / "plugins").mkdir(parents = True)
    (hidden / "plugins" / "manifest.json").write_text("{}", encoding = "utf-8")
    visible = source / "notes" / "v1.0"
    visible.mkdir(parents = True, exist_ok = True)
    (visible / "note.md").write_text("visible note", encoding = "utf-8")
    original_scandir = os.scandir

    def guarded_scandir(path):
        assert Path(path) != hidden, "Hidden directories must not be traversed"
        return original_scandir(path)

    monkeypatch.setattr(folder_sync.os, "scandir", guarded_scandir)
    found, _ = folder_sync._scan(str(source))
    assert set(found) == {"notes/v1.0/note.md"}


@requires_sqlite_vec
@pytest.mark.parametrize("already_indexed", [False, True])
def test_sync_removes_documents_in_a_dot_directory(rag_home, stub_embeddings, already_indexed):
    source, folder = _folder(rag_home)
    notes = source / "notes"
    notes.mkdir()
    (notes / "note.txt").write_text("hiddencontenttoken", encoding = "utf-8")
    (source / "visible.txt").write_text("visiblecontenttoken", encoding = "utf-8")
    assert _run(folder["id"])["discovered"] == 2

    notes.rename(source / ".obsidian")
    if already_indexed:
        # reproduce a mapping created before dot directories were excluded.
        folder_sync._rename_mapping(folder["id"], "notes/note.txt", ".obsidian/note.txt")
    result = _run(folder["id"])
    assert result["status"] == "completed"
    assert result["discovered"] == 1
    assert result["deleted"] == 1
    with _connection() as conn:
        assert not store.search_lexical(conn, folder["scope"], "hiddencontenttoken", 5)
        assert store.search_lexical(conn, folder["scope"], "visiblecontenttoken", 5)
    assert (source / ".obsidian" / "note.txt").is_file()


def test_scan_skips_revisited_directory_identity(rag_home, monkeypatch):
    source = rag_home / "cycle"
    loop = source / "loop"
    loop.mkdir(parents = True)
    (source / "notes.txt").write_text("alpha", encoding = "utf-8")
    original_scandir = os.scandir
    scanned = []

    def cycle_scandir(path):
        path = os.fspath(path)
        scanned.append(path)
        if path == str(loop):
            if scanned.count(path) > 1:
                raise AssertionError("revisited directory identity")
            return original_scandir(source)
        return original_scandir(path)

    monkeypatch.setattr(folder_sync.os, "scandir", cycle_scandir)

    found, _ = folder_sync._scan(str(source))

    assert set(found) == {"notes.txt"}
    assert scanned.count(str(loop)) == 1


@pytest.mark.parametrize("directory_identity", [(0, 0), (123, 456)])
def test_scan_keeps_distinct_directories_with_duplicate_identity(
    rag_home, monkeypatch, directory_identity
):
    source = rag_home / "duplicate-identities"
    first = source / "first"
    second = source / "second"
    first.mkdir(parents = True)
    second.mkdir()
    (first / "first.txt").write_text("first", encoding = "utf-8")
    (second / "second.txt").write_text("second", encoding = "utf-8")
    original_scandir = os.scandir

    class WeakIdentityEntry:
        def __init__(self, entry):
            self._entry = entry

        def __getattr__(self, name):
            return getattr(self._entry, name)

        def stat(self, *, follow_symlinks = True):
            if self._entry.is_dir(follow_symlinks = follow_symlinks):
                return SimpleNamespace(st_dev = directory_identity[0], st_ino = directory_identity[1])
            return self._entry.stat(follow_symlinks = follow_symlinks)

    class WeakIdentityScandir:
        def __init__(self, path):
            self._entries = original_scandir(path)

        def __enter__(self):
            self._entries.__enter__()
            return self

        def __exit__(self, *args):
            return self._entries.__exit__(*args)

        def __iter__(self):
            return (WeakIdentityEntry(entry) for entry in self._entries)

    monkeypatch.setattr(folder_sync, "_root_identity", lambda root: directory_identity)
    monkeypatch.setattr(folder_sync.os, "scandir", WeakIdentityScandir)

    found, _ = folder_sync._scan(str(source))

    assert set(found) == {"first/first.txt", "second/second.txt"}


@requires_sqlite_vec
def test_reconcile_pins_one_embedding_model_for_every_file(rag_home, stub_embeddings, monkeypatch):
    source, folder = _folder(rag_home)
    (source / "first.txt").write_text("first words", encoding = "utf-8")
    (source / "second.txt").write_text("second words", encoding = "utf-8")
    resolved = []
    models = []

    def effective_model():
        resolved.append(True)
        return "model/one" if len(resolved) == 1 else "model/two"

    original_start = folder_sync.ingestion.start_ingestion

    def capture_model(*args, **kwargs):
        models.append(kwargs.get("model_name"))
        return original_start(*args, **kwargs)

    monkeypatch.setattr(folder_sync.config, "effective_embedding_model", effective_model)
    monkeypatch.setattr(folder_sync.ingestion, "start_ingestion", capture_model)

    assert _run(folder["id"])["status"] == "completed"
    assert len(resolved) == 1
    assert models == ["model/one", "model/one"]


@requires_sqlite_vec
def test_reconcile_overlaps_the_next_parse_with_embedding(rag_home, stub_embeddings, monkeypatch):
    source, folder = _folder(rag_home)
    (source / "a-first.txt").write_text("first document words", encoding = "utf-8")
    (source / "b-second.txt").write_text("second document words", encoding = "utf-8")
    monkeypatch.setattr(folder_sync.config, "FOLDER_INGEST_WORKERS", 2)

    from core.rag import embeddings

    real_parse = folder_sync.ingestion.parsers.parse
    real_encode = embeddings.encode
    second_parsed = threading.Event()
    overlap_observed = []

    def observe_parse(path):
        pages = real_parse(path)
        if any("second document" in page.text for page in pages):
            second_parsed.set()
        return pages

    def observe_encode(
        texts,
        *,
        model_name = None,
        normalize = True,
    ):
        if any("first document" in text for text in texts):
            overlap_observed.append(second_parsed.wait(5))
        return real_encode(texts, model_name = model_name, normalize = normalize)

    monkeypatch.setattr(folder_sync.ingestion.parsers, "parse", observe_parse)
    monkeypatch.setattr(embeddings, "encode", observe_encode)

    result = _run(folder["id"])

    assert result["status"] == "completed"
    assert overlap_observed == [True]
    assert (
        _row(
            "SELECT COUNT(*) AS count FROM linked_folder_files WHERE folder_id=?",
            (folder["id"],),
        )["count"]
        == 2
    )


@requires_sqlite_vec
def test_reconcile_keeps_successful_sibling_when_parallel_ingest_fails(
    rag_home, stub_embeddings, monkeypatch
):
    source, folder = _folder(rag_home)
    (source / "a-good.txt").write_text("successful sibling words", encoding = "utf-8")
    (source / "b-fails.txt").write_text("failed sibling words", encoding = "utf-8")
    monkeypatch.setattr(folder_sync.config, "FOLDER_INGEST_WORKERS", 2)
    real_start = folder_sync.ingestion.start_ingestion

    def fail_one(*args, **kwargs):
        if args[3] == "b-fails.txt":
            raise RuntimeError("synthetic ingestion failure")
        return real_start(*args, **kwargs)

    monkeypatch.setattr(folder_sync.ingestion, "start_ingestion", fail_one)

    result = _run(folder["id"])

    assert result["status"] == "failed"
    assert result["failed"] == 1
    with _connection() as conn:
        paths = {
            row["relative_path"]
            for row in conn.execute(
                "SELECT relative_path FROM linked_folder_files WHERE folder_id=?",
                (folder["id"],),
            )
        }
        assert paths == {"a-good.txt"}
        assert store.search_lexical(conn, folder["scope"], "successful", 5)
        assert not store.search_lexical(conn, folder["scope"], "failed", 5)


@requires_sqlite_vec
def test_reconcile_ingests_new_files_alongside_renames(rag_home, stub_embeddings, monkeypatch):
    source, folder = _folder(rag_home)
    (source / "original.txt").write_text("original searchable text", encoding = "utf-8")
    assert _run(folder["id"], rebuild = True)["status"] == "completed"
    (source / "original.txt").rename(source / "renamed.txt")
    (source / "new.txt").write_text("newly added searchable text", encoding = "utf-8")

    progress = []
    real_set_job = folder_sync._set_job

    def track_progress(job_id, **kwargs):
        if "progress" in kwargs:
            progress.append(kwargs["progress"])
        return real_set_job(job_id, **kwargs)

    monkeypatch.setattr(folder_sync, "_set_job", track_progress)
    result = _run(folder["id"])

    assert result["status"] == "completed"
    assert result["added"] == 1
    assert result["renamed"] == 1
    assert result["failed"] == 0
    assert progress and all(0 <= value <= 1 for value in progress)
    assert progress == sorted(progress)
    with _connection() as conn:
        paths = {
            row["relative_path"]
            for row in conn.execute(
                "SELECT relative_path FROM linked_folder_files WHERE folder_id=?",
                (folder["id"],),
            )
        }
        assert paths == {"new.txt", "renamed.txt"}
        assert store.search_lexical(conn, folder["scope"], "newly", 5)
        assert conn.execute("SELECT COUNT(*) FROM ingestion_jobs").fetchone()[0] == 0


@requires_sqlite_vec
def test_reconcile_retains_mapping_when_missing_file_reappears(
    rag_home, stub_embeddings, monkeypatch
):
    source, folder = _folder(rag_home)
    linked = source / "notes.txt"
    linked.write_text("durable words", encoding = "utf-8")
    assert _run(folder["id"])["status"] == "completed"
    before = _mapping(folder)
    linked.unlink()
    original_scan = folder_sync._scan

    def restore_after_scan(*args, **kwargs):
        result = original_scan(*args, **kwargs)
        linked.write_text("durable words", encoding = "utf-8")
        return result

    monkeypatch.setattr(folder_sync, "_scan", restore_after_scan)
    result = _run(folder["id"])

    assert result["status"] == "failed"
    assert result["deleted"] == 0
    with _connection() as conn:
        after = _shared_setup_1(conn, folder)
        assert after["document_id"] == before["document_id"]
        assert store.search_lexical(conn, folder["scope"], "durable", 5)


@requires_sqlite_vec
def test_extension_changing_rename_reingests_with_the_new_parser(rag_home, stub_embeddings):
    source, folder = _folder(rag_home)
    original = source / "notes.html"
    original.write_text(
        "<p>visible alpha</p><script>hiddenscripttoken</script>",
        encoding = "utf-8",
    )
    assert _run(folder["id"])["status"] == "completed"
    with _connection() as conn:
        before = dict(
            conn.execute(
                "SELECT * FROM linked_folder_files WHERE folder_id=?", (folder["id"],)
            ).fetchone()
        )
        assert not store.search_lexical(conn, folder["scope"], "hiddenscripttoken", 5)

    original.rename(source / "notes.txt")
    result = _run(folder["id"])
    assert result["status"] == "completed"
    assert result["added"] == 1
    assert result["deleted"] == 1
    with _connection() as conn:
        after = _shared_setup_1(conn, folder)
        assert after["relative_path"] == "notes.txt"
        assert after["document_id"] != before["document_id"]
        assert store.get_document(conn, before["document_id"]) is None
        assert store.search_lexical(conn, folder["scope"], "hiddenscripttoken", 5)


@requires_sqlite_vec
def test_rename_reuse_verifies_content_before_reusing_the_document(rag_home, stub_embeddings):
    source, folder = _folder(rag_home)
    original = source / "original.txt"
    original.write_text("first words", encoding = "utf-8")
    assert _run(folder["id"])["status"] == "completed"
    before = _mapping(folder)

    renamed = source / "renamed.txt"
    original.rename(renamed)
    renamed.write_text("other words", encoding = "utf-8")
    os.utime(renamed, ns = (renamed.stat().st_atime_ns, before["mtime_ns"]))
    assert renamed.stat().st_ino == before["inode"]
    assert renamed.stat().st_size == before["size_bytes"]

    result = _run(folder["id"])
    assert result["renamed"] == 0
    assert result["added"] == 1
    assert result["deleted"] == 1
    with _connection() as conn:
        after = _shared_setup_1(conn, folder)
        assert after["document_id"] != before["document_id"]
        assert store.search_lexical(conn, folder["scope"], "other", 5)


@requires_sqlite_vec
def test_edited_rename_failure_retains_the_prior_mapping(rag_home, stub_embeddings, monkeypatch):
    source, folder = _folder(rag_home)
    original = source / "original.txt"
    original.write_text("durable prior words", encoding = "utf-8")
    assert _run(folder["id"])["status"] == "completed"
    before = _mapping(folder)

    renamed = source / "renamed.txt"
    original.rename(renamed)
    renamed.write_text("replacement content that fails", encoding = "utf-8")
    assert renamed.stat().st_ino == before["inode"]
    _shared_setup_2(monkeypatch)

    result = _run(folder["id"])
    assert result["status"] == "failed"
    with _connection() as conn:
        current = dict(
            conn.execute(
                "SELECT * FROM linked_folder_files WHERE folder_id=?", (folder["id"],)
            ).fetchone()
        )
        assert current["relative_path"] == "original.txt"
        assert current["document_id"] == before["document_id"]
        assert store.search_lexical(conn, folder["scope"], "durable", 5)


@requires_sqlite_vec
def test_rename_over_existing_path_failure_retains_both_prior_mappings(
    rag_home, stub_embeddings, monkeypatch
):
    source, folder = _folder(rag_home)
    old = source / "old.txt"
    destination = source / "destination.txt"
    old.write_text("durable source", encoding = "utf-8")
    destination.write_text("durable destination", encoding = "utf-8")
    assert _run(folder["id"])["status"] == "completed"
    os.replace(old, destination)
    _shared_setup_2(monkeypatch)

    result = _run(folder["id"])

    assert result["status"] == "failed"
    with _connection() as conn:
        paths = {
            row["relative_path"]
            for row in conn.execute(
                "SELECT relative_path FROM linked_folder_files WHERE folder_id=?",
                (folder["id"],),
            )
        }
        assert paths == {"old.txt", "destination.txt"}
        assert store.search_lexical(conn, folder["scope"], "source", 5)
        assert store.search_lexical(conn, folder["scope"], "destination", 5)


@requires_sqlite_vec
def test_changed_file_failure_and_unavailable_scan_retain_prior_index(
    rag_home, stub_embeddings, monkeypatch
):
    source, folder = _folder(rag_home, scope_type = "project")
    path = source / "notes.txt"
    path.write_text("durable prior words", encoding = "utf-8")
    assert _run(folder["id"])["status"] == "completed"
    prior = _mapping(folder)

    path.write_text("replacement content that fails", encoding = "utf-8")
    _shared_setup_2(monkeypatch)
    failed = _run(folder["id"])
    assert failed["status"] == "failed"
    with _connection() as conn:
        current = conn.execute(
            "SELECT document_id FROM linked_folder_files WHERE folder_id=?", (folder["id"],)
        ).fetchone()
        assert current["document_id"] == prior["document_id"]
        assert store.search_lexical(conn, folder["scope"], "durable", 5)

    source.rename(rag_home / "unavailable")
    unavailable = _run(folder["id"])
    assert unavailable["status"] == "failed"
    with _connection() as conn:
        assert (
            conn.execute(
                "SELECT document_id FROM linked_folder_files WHERE folder_id=?", (folder["id"],)
            ).fetchone()["document_id"]
            == prior["document_id"]
        )


@requires_sqlite_vec
def test_replaced_empty_root_fails_and_retains_prior_index(rag_home, stub_embeddings):
    source, folder = _folder(rag_home)
    (source / "notes.txt").write_text("retained root document", encoding = "utf-8")
    assert _run(folder["id"])["status"] == "completed"
    prior = _mapping(folder)

    source.rename(rag_home / "replaced-source")
    source.mkdir()
    result = _run(folder["id"])
    assert result["status"] == "failed"
    assert "identity changed" in result["error"]
    with _connection() as conn:
        current = conn.execute(
            "SELECT document_id FROM linked_folder_files WHERE folder_id=?", (folder["id"],)
        ).fetchone()
        assert current["document_id"] == prior["document_id"]
        assert store.get_document(conn, prior["document_id"]) is not None
        assert store.search_lexical(conn, folder["scope"], "retained", 5)


@requires_sqlite_vec
def test_reauthorizing_same_path_refreshes_root_identity_and_retains_mappings(
    rag_home, stub_embeddings
):
    source, folder = _folder(rag_home)
    (source / "notes.txt").write_text("retained after remount", encoding = "utf-8")
    assert _run(folder["id"])["status"] == "completed"
    with _connection() as conn:
        mapping_before = dict(
            conn.execute(
                "SELECT * FROM linked_folder_files WHERE folder_id=?", (folder["id"],)
            ).fetchone()
        )
        conn.execute(
            "UPDATE linked_folders SET root_device=-1, root_inode=-1 WHERE id=?", (folder["id"],)
        )
        conn.commit()

    refreshed = {}
    reauthorized = threading.Event()

    def reauthorize():
        refreshed.update(
            folder_sync.create_folder(
                scope_type = "knowledge_base",
                scope_id = "scope-1",
                path = str(source),
            )
        )
        reauthorized.set()

    with folder_sync._folder_lock(folder["id"]):
        thread = threading.Thread(target = reauthorize)
        thread.start()
        assert not reauthorized.wait(0.1)
    thread.join(timeout = 1)

    source_stat = source.stat()
    assert reauthorized.is_set()
    assert refreshed["id"] == folder["id"]
    # Identities above SQLite's signed max are stored as hex (common for Windows device ids).
    loaded = folder_sync._load_identity(refreshed["root_device"], refreshed["root_inode"])
    assert loaded == (source_stat.st_dev, source_stat.st_ino), _identity_mismatch(
        loaded,
        (source_stat.st_dev, source_stat.st_ino),
        (refreshed["root_device"], refreshed["root_inode"]),
    )
    with _connection() as conn:
        mapping_after = dict(
            conn.execute(
                "SELECT * FROM linked_folder_files WHERE folder_id=?", (folder["id"],)
            ).fetchone()
        )
        assert mapping_after["document_id"] == mapping_before["document_id"]
        assert store.search_lexical(conn, folder["scope"], "remount", 5)


@pytest.fixture
def disk(monkeypatch):
    if not hasattr(os, "makedev"):
        pytest.skip(reason = "These disk-number cases require POSIX device IDs")
    disk = SimpleNamespace(major = 8, number = 0, uuid = "first")
    root_identity = folder_sync._root_identity

    def numbered(root):
        return os.makedev(disk.major, disk.number), root_identity(root)[1]

    monkeypatch.setattr(folder_sync, "_root_identity", numbered)
    monkeypatch.setattr(
        folder_sync,
        "project_working_folder_stable_identity",
        lambda path, identity: disk.uuid and f"fsid:{disk.uuid}:{identity[1]}",
        raising = False,
    )
    return disk


@requires_sqlite_vec
@pytest.mark.parametrize("scope_type", ["knowledge_base", "project"])
def test_folder_keeps_syncing_when_its_disk_gets_a_new_number(
    rag_home, stub_embeddings, disk, scope_type
):
    source, folder = _folder(rag_home, scope_type)
    for name in ("fees", "hours", "gone1", "gone2"):
        (source / f"{name}.txt").write_text(f"shared {name}", encoding = "utf-8")
    assert _run(folder["id"])["status"] == "completed"
    for number in (1, 2):
        disk.number = number
        with _connection() as conn:
            conn.execute("UPDATE linked_folder_files SET device=device-1")
            conn.commit()
        (source / "fees.txt").write_text(f"shared price {number}", encoding = "utf-8")
        (source / f"new{number}.txt").write_text(f"shared new {number}", encoding = "utf-8")
        (source / f"gone{number}.txt").unlink()

        job = _run(folder["id"])

        assert (job["status"], job["error"]) == ("completed", None)
        assert (job["added"], job["changed"], job["deleted"]) == (1, 1, 1)
        chunks = {row[0]: row[2] for row in _index_rows(folder)["chunks"]}
        assert f"shared price {number}" in chunks["fees.txt"]


@requires_sqlite_vec
@pytest.mark.parametrize(
    ("major", "saved", "current"),
    [
        pytest.param(0, "fsid:first:5", "fsid:second:5", id = "network-drive-with-a-new-id"),
        pytest.param(0, "fsid:first:5@1.aa", "fsid:first:5@1.bb", id = "git-checkout-in-docker"),
        pytest.param(
            8, "apfs:first:5:new", "apfs:first:5:old", id = "restore-of-older-files-on-a-mac"
        ),
    ],
)
def test_folder_with_the_same_number_keeps_syncing(
    rag_home, stub_embeddings, disk, monkeypatch, major, saved, current
):
    disk.major, stable = major, saved
    monkeypatch.setattr(
        folder_sync, "project_working_folder_stable_identity", lambda path, identity: stable
    )
    source, folder = _folder(rag_home)
    assert _run(folder["id"])["status"] == "completed"
    stable = current
    (source / "fees.txt").write_text("shared price", encoding = "utf-8")

    job = _run(folder["id"])

    assert (job["status"], job["error"], job["added"]) == ("completed", None, 1)
    assert folder_sync.get_folder(folder["id"])["root_stable_identity"].endswith(current)


@requires_sqlite_vec
@pytest.mark.parametrize(
    ("number", "uuid", "replacement"),
    [
        pytest.param(0, "second", None, id = "other-disk-with-both-numbers-equal"),
        pytest.param(1, "second", None, id = "other-disk-with-the-same-folder-number"),
        pytest.param(1, "second", "folder", id = "empty-mount-point"),
        pytest.param(1, "first", "folder", id = "renamed-and-made-again"),
        pytest.param(1, "first", "link", id = "link"),
        pytest.param(1, None, None, id = "disk-without-an-id"),
    ],
)
def test_another_disk_or_folder_at_the_path_is_refused(
    rag_home, stub_embeddings, disk, number, uuid, replacement
):
    source, folder = _folder(rag_home)
    (source / "mine.txt").write_text("shared mine", encoding = "utf-8")
    assert _run(folder["id"])["status"] == "completed"
    before = _index_rows(folder)
    moved = rag_home / "moved"
    if replacement:
        source.rename(moved)
    if replacement == "folder":
        source.mkdir()
    elif replacement == "link":
        try:
            source.symlink_to(moved, target_is_directory = True)
        except OSError:
            pytest.skip(reason = "This filesystem cannot create directory symlinks")
    else:
        (source / "other.txt").write_text("shared other", encoding = "utf-8")
    disk.number, disk.uuid = number, uuid

    job = _run(folder["id"])

    assert job["status"] == "failed"
    assert "identity changed" in job["error"] or "regular directory" in job["error"]
    assert _index_rows(folder) == before

    if replacement:
        source.rmdir() if replacement == "folder" else source.unlink()
        moved.rename(source)
    disk.number, disk.uuid = 0, "first"
    assert _run(folder["id"])["status"] == "completed"


@requires_sqlite_vec
@pytest.mark.parametrize("added_again", [False, True])
def test_link_from_an_older_build_gains_the_stable_identity(
    rag_home, stub_embeddings, disk, added_again
):
    source, folder = _folder(rag_home)
    with _connection() as conn:
        conn.execute("ALTER TABLE linked_folders DROP COLUMN root_stable_identity")
        conn.commit()
    rag_db.reset_schema_state_for_tests()
    assert folder_sync.get_folder(folder["id"])["root_stable_identity"] is None

    disk.number = 1
    assert "identity changed" in _run(folder["id"])["error"]
    if added_again:
        folder_sync.create_folder(scope_type = "knowledge_base", scope_id = "scope-1", path = str(source))
    else:
        disk.number = 0
        assert _run(folder["id"])["status"] == "completed"
    disk.number = 2
    assert _run(folder["id"])["status"] == "completed"


@requires_sqlite_vec
def test_folder_added_again_in_an_older_build_replaces_the_stable_identity(
    rag_home, stub_embeddings, disk
):
    source, folder = _folder(rag_home)
    assert _run(folder["id"])["status"] == "completed"
    moved, other = rag_home / "moved", rag_home / "other"
    source.rename(moved)
    source.mkdir()
    with _connection() as conn:
        conn.execute(
            "UPDATE linked_folders SET root_device=?, root_inode=?",
            folder_sync._store_identity(folder_sync._root_identity(str(source))),
        )
        conn.commit()
    assert _run(folder["id"])["status"] == "completed"
    disk.number = 1
    assert _run(folder["id"])["status"] == "completed"
    source.rename(other)
    moved.rename(source)
    assert "identity changed" in _run(folder["id"])["error"]


@requires_sqlite_vec
def test_failed_disk_id_probe_falls_back_to_the_device_check(rag_home, stub_embeddings, disk):
    _, folder = _folder(rag_home)
    disk.uuid = None
    assert _run(folder["id"])["status"] == "completed"
    disk.number = 1
    assert "identity changed" in _run(folder["id"])["error"]
    disk.uuid = "first"
    assert _run(folder["id"])["status"] == "completed"


@pytest.mark.parametrize("source_name", ["source", "source "])
def test_directory_lease_contract_preserves_path_and_purpose(rag_home, source_name):
    if source_name.endswith(" ") and os.name == "nt":
        # Win32 strips trailing spaces from path components, so this pair cannot exist there.
        pytest.skip("Windows cannot hold a directory whose name ends in a space")
    source = rag_home / source_name
    source.mkdir()
    if source_name.endswith(" "):
        (rag_home / source_name.rstrip()).mkdir()
    calls = []
    identity = (source.stat().st_dev, source.stat().st_ino)

    def verify(lease, **kwargs):
        calls.append((lease, kwargs))
        return SimpleNamespace(
            canonical_path = source,
            device_id = identity[0],
            file_id = identity[1],
        )

    from routes.rag import _resolve_linked_folder_path

    assert _resolve_linked_folder_path("signed", verifier = verify) == (str(source), identity)
    assert calls[0][0] == "signed"
    assert calls[0][1] == {
        "operation": "link-documents",
        "expected_kind": "document-folder",
        "expected_path_type": "directory",
    }


@requires_sqlite_vec
def test_registration_rechecks_the_signed_folder_identity(rag_home, monkeypatch):
    source = rag_home / "identity-race"
    source.mkdir()
    signed_identity = (source.stat().st_dev, source.stat().st_ino)
    replacement_identity = (signed_identity[0], signed_identity[1] + 1)
    identities = iter((signed_identity, replacement_identity))
    monkeypatch.setattr(folder_sync, "_root_identity", lambda path: next(identities))

    with pytest.raises(ValueError, match = "changed after it was selected"):
        folder_sync.create_folder(
            scope_type = "project",
            scope_id = "identity-race",
            path = str(source),
            expected_identity = signed_identity,
        )

    assert folder_sync.list_folders(store.project_scope("identity-race")) == []


@requires_sqlite_vec
def test_large_windows_root_identity_round_trips_through_sqlite(rag_home, monkeypatch):
    source = rag_home / "large-identity"
    source.mkdir()
    identity = (1 << 63, 1 << 127)
    monkeypatch.setattr(folder_sync, "_root_identity", lambda path: identity)

    folder = folder_sync.create_folder(
        scope_type = "knowledge_base",
        scope_id = "large-identity",
        path = str(source),
        expected_identity = identity,
    )

    assert folder_sync._load_identity(folder["root_device"], folder["root_inode"]) == identity


@requires_sqlite_vec
def test_large_windows_file_identity_round_trips_through_sqlite(
    rag_home, stub_embeddings, monkeypatch
):
    """CPython 3.12+ reads st_ino from FILE_ID_INFO, so a ReFS file id is 128-bit."""
    source, folder = _folder(rag_home)
    (source / "notes.txt").write_text("large identity text", encoding = "utf-8")
    identity = (1 << 63, 1 << 127)
    real_scan, real_snapshot = folder_sync._scan, folder_sync._snapshot

    def scan(
        root,
        expected_identity = None,
        report = None,
        excluded = None,
    ):
        found, root_identity = real_scan(root, expected_identity, report, excluded)
        for metadata in found.values():
            metadata["scanned"], (metadata["device"], metadata["inode"]) = (
                (metadata["device"], metadata["inode"]),
                identity,
            )
        return found, root_identity

    monkeypatch.setattr(folder_sync, "_scan", scan)
    monkeypatch.setattr(
        folder_sync,
        "_snapshot",
        lambda root, metadata: real_snapshot(
            root, {**metadata, "device": metadata["scanned"][0], "inode": metadata["scanned"][1]}
        ),
    )

    assert _run(folder["id"])["status"] == "completed"
    row = _mapping(folder)
    loaded = folder_sync._load_identity(row["device"], row["inode"])
    assert loaded == identity, _identity_mismatch(loaded, identity, (row["device"], row["inode"]))
    assert _run(folder["id"])["changed"] == 0


@pytest.mark.parametrize(
    "value",
    [0, 1, (1 << 63) - 2, (1 << 63) - 1, 1 << 63, (1 << 63) + 1, (1 << 64) - 1, 1 << 127],
    ids = ["zero", "one", "below-max", "at-max", "at-2-63", "above-2-63", "uint64-max", "refs-128"],
)
def test_identities_round_trip_across_the_sqlite_integer_boundary(value):
    """os.stat ids are unsigned, SQLite INTEGER is signed, and the encoding straddles that edge."""
    stored = folder_sync._store_identity((value, value))
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.execute("CREATE TABLE ids(device INTEGER, inode INTEGER)")
        conn.execute("INSERT INTO ids VALUES(?,?)", stored)
        read = tuple(conn.execute("SELECT device, inode FROM ids").fetchone())

    loaded = folder_sync._load_identity(*read)
    assert loaded == (value, value), _identity_mismatch(loaded, (value, value), read)
    fits = value <= folder_sync._SQLITE_INTEGER_MAX
    assert isinstance(read[0], int) is fits, (
        f"{value} was stored as {read[0]!r}; a value that {'fits' if fits else 'overflows'} "
        f"SQLite's signed range must be written as {'an integer' if fits else 'text'}"
    )


@requires_sqlite_vec
def test_reauthorizing_encodes_a_root_identity_above_the_sqlite_maximum(
    rag_home, stub_embeddings, monkeypatch
):
    """Windows volume serials use all 64 bits, which can overflow SQLite INTEGER."""
    source, folder = _folder(rag_home)
    (source / "notes.txt").write_text("kept across the remount", encoding = "utf-8")
    assert _run(folder["id"])["status"] == "completed"
    identity = (0xAC8C2FEF8C2FB32E, 1 << 127)

    monkeypatch.setattr(folder_sync, "_root_identity", lambda path: identity)

    refreshed = folder_sync.create_folder(
        scope_type = "knowledge_base",
        scope_id = "scope-1",
        path = str(source),
    )

    assert refreshed["id"] == folder["id"]
    stored = (refreshed["root_device"], refreshed["root_inode"])
    loaded = folder_sync._load_identity(*stored)
    assert loaded == identity, _identity_mismatch(loaded, identity, stored)
    assert _run(folder["id"])["status"] == "completed"


def test_validate_folder_rejects_symlink_root(rag_home):
    source = rag_home / "source"
    source.mkdir()
    alias = rag_home / "alias"
    try:
        alias.symlink_to(source, target_is_directory = True)
    except OSError:
        pytest.skip("directory symlinks are unavailable")
    with pytest.raises(ValueError, match = "Symbolic-link"):
        folder_sync.validate_folder_path(str(alias))


def test_snapshot_copy_is_bounded_to_the_validated_size():
    target = io.BytesIO()
    with pytest.raises(RuntimeError, match = "changed while it was copied"):
        folder_sync._copy_exact(io.BytesIO(b"validated-and-growing"), target, 9)
    assert target.getvalue() == b"validated"


def _snapshot_metadata(document: Path, **overrides) -> dict:
    stats = os.stat(document)
    return {
        "path": str(document),
        "size_bytes": stats.st_size,
        "mtime_ns": stats.st_mtime_ns,
        "device": stats.st_dev,
        "inode": stats.st_ino,
    } | overrides


def test_snapshot_copies_the_source_byte_for_byte(rag_home):
    """CRLF runs and 0x1A bytes must survive: a text-mode read would eat both."""
    source = rag_home / "binary-source"
    source.mkdir()
    document = source / "notes.md"
    payload = b"first line\r\nsecond line\x1athird line\r\n"
    document.write_bytes(payload)

    snapshot = folder_sync._snapshot(str(source), _snapshot_metadata(document))

    _shared_setup_6(payload, snapshot)


def test_snapshot_accepts_a_source_the_scan_could_not_identify(rag_home):
    """os.scandir reports st_dev/st_ino as 0 on Windows, so every file failed there."""
    source = rag_home / "identity-less"
    source.mkdir()
    document = source / "notes.md"
    payload = b"windows scandir reports no identity\n"
    document.write_bytes(payload)
    metadata = _snapshot_metadata(document, device = 0, inode = 0)

    snapshot = folder_sync._snapshot(str(source), metadata)

    _shared_setup_6(payload, snapshot)


def test_snapshot_still_rejects_a_changed_source_without_an_identity(rag_home):
    source = rag_home / "identity-less-changed"
    source.mkdir()
    document = source / "notes.md"
    document.write_bytes(b"original")
    metadata = _snapshot_metadata(document, device = 0, inode = 0)
    document.write_bytes(b"replaced with a longer body")

    with pytest.raises(RuntimeError, match = "changed during reconciliation"):
        folder_sync._snapshot(str(source), metadata)


def test_snapshot_rejects_a_source_swapped_mid_copy_without_an_identity(rag_home, monkeypatch):
    """The post-copy check compares fstat to fstat, so it still works with no scan identity."""
    source = rag_home / "identity-less-swapped"
    source.mkdir()
    document = source / "notes.md"
    document.write_bytes(b"stable body")
    metadata = _snapshot_metadata(document, device = 0, inode = 0)
    real_copy = folder_sync._copy_exact

    def copy_then_touch(src, dst, size):
        real_copy(src, dst, size)
        with open(document, "ab") as handle:
            handle.write(b" appended")

    monkeypatch.setattr(folder_sync, "_copy_exact", copy_then_touch)

    with pytest.raises(RuntimeError, match = "changed while it was copied"):
        folder_sync._snapshot(str(source), metadata)


def test_snapshot_compares_the_identity_when_the_scan_recorded_one(rag_home):
    source = rag_home / "identity-kept"
    source.mkdir()
    document = source / "notes.md"
    document.write_bytes(b"same size body")
    metadata = _snapshot_metadata(document, inode = os.stat(document).st_ino + 1)

    with pytest.raises(RuntimeError, match = "changed during reconciliation"):
        folder_sync._snapshot(str(source), metadata)


def test_snapshot_ignores_a_path_recovered_identity_os_fstat_disagrees_with(rag_home):
    """Shared-folder and WebDAV drivers give os.lstat and os.fstat different ids for one file."""
    source = rag_home / "identity-unstable"
    source.mkdir()
    document = source / "notes.md"
    payload = b"the scan recovered an id os.fstat will not repeat\n"
    document.write_bytes(payload)
    metadata = _snapshot_metadata(
        document, inode = os.stat(document).st_ino + 1, identity_from_path = True
    )

    snapshot = folder_sync._snapshot(str(source), metadata)

    _shared_setup_6(payload, snapshot)


@requires_sqlite_vec
def test_linked_folders_cannot_overlap_within_a_scope(rag_home):
    parent = rag_home / "parent"
    child = parent / "child"
    child.mkdir(parents = True)
    folder_sync.create_folder(scope_type = "project", scope_id = "one", path = str(parent))

    with pytest.raises(ValueError, match = "cannot overlap"):
        folder_sync.create_folder(scope_type = "project", scope_id = "one", path = str(child))

    other_scope = folder_sync.create_folder(scope_type = "project", scope_id = "two", path = str(child))
    assert other_scope["path"] == str(child)


@requires_sqlite_vec
def test_linked_folder_rejects_managed_rag_uploads_overlap(rag_home):
    from utils.paths import ensure_dir, rag_uploads_root

    uploads = ensure_dir(rag_uploads_root())
    uploads_child = uploads / "child"
    uploads_child.mkdir()
    for path in [uploads.parent, uploads, uploads_child]:
        with pytest.raises(ValueError, match = "managed RAG uploads"):
            folder_sync.create_folder(scope_type = "project", scope_id = "one", path = str(path))


def test_backend_routes_match_linked_folder_client_contract():
    from routes.rag import LinkFolderRequest, router

    paths = {route.path for route in router.routes}
    assert {
        "/linked-folders",
        "/knowledge-bases/{kb_id}/linked-folders",
        "/projects/{project_id}/linked-folders",
        "/linked-folders/{folder_id}/sync",
        "/linked-folders/{folder_id}/rebuild",
        "/linked-folder-jobs/{job_id}",
        "/linked-folder-jobs/{job_id}/events",
    } <= paths
    assert "path" not in LinkFolderRequest.model_fields
    assert LinkFolderRequest.model_fields["native_path_lease"].is_required()


@requires_sqlite_vec
def test_same_size_same_mtime_inode_replacement_is_reconciled(rag_home, stub_embeddings):
    source, folder = _folder(rag_home)
    path = source / "notes.txt"
    path.write_text("first text", encoding = "utf-8")
    assert _run(folder["id"])["status"] == "completed"
    before = _mapping(folder)

    replacement = source / "replacement.txt"
    replacement.write_text("other text", encoding = "utf-8")
    os.utime(replacement, ns = (path.stat().st_atime_ns, path.stat().st_mtime_ns))
    replacement.replace(path)
    assert path.stat().st_size == before["size_bytes"]
    assert path.stat().st_mtime_ns == before["mtime_ns"]

    result = _run(folder["id"])
    assert result["changed"] == 1
    with _connection() as conn:
        after = _shared_setup_1(conn, folder)
        assert after["inode"] != before["inode"]
        assert after["document_id"] != before["document_id"]
        assert store.search_lexical(conn, folder["scope"], "other", 5)


class _IdentitylessStat:
    """DirEntry.stat as Windows returns it: FindFirstFileW carries no file index."""

    st_dev = 0
    st_ino = 0

    def __init__(self, stats):
        self._stats = stats

    def __getattr__(self, name):
        return getattr(self._stats, name)


class _IdentitylessEntry:
    def __init__(self, entry):
        self._entry = entry

    def stat(self, *, follow_symlinks = True):
        return _IdentitylessStat(self._entry.stat(follow_symlinks = follow_symlinks))

    def __getattr__(self, name):
        return getattr(self._entry, name)


@pytest.fixture
def windows_scandir(monkeypatch):
    """Strip the identity os.scandir cannot supply on Windows, leaving os.lstat intact."""
    real_scandir = os.scandir

    @contextmanager
    def scandir(directory):
        with real_scandir(directory) as entries:
            yield [_IdentitylessEntry(entry) for entry in entries]

    monkeypatch.setattr(folder_sync.os, "scandir", scandir)


@requires_sqlite_vec
def test_same_size_same_mtime_replacement_is_reconciled_without_a_scandir_identity(
    rag_home, stub_embeddings, windows_scandir
):
    """The scan must recover the identity itself, or Windows indexes go stale forever."""
    source, folder = _folder(rag_home)
    path = source / "notes.txt"
    path.write_text("first text", encoding = "utf-8")
    assert _run(folder["id"])["status"] == "completed"
    before = _mapping(folder)
    assert before["inode"] not in (None, 0, "0")

    replacement = source / "replacement.txt"
    replacement.write_text("other text", encoding = "utf-8")
    os.utime(replacement, ns = (path.stat().st_atime_ns, path.stat().st_mtime_ns))
    replacement.replace(path)
    assert path.stat().st_size == before["size_bytes"]
    assert path.stat().st_mtime_ns == before["mtime_ns"]

    assert _run(folder["id"])["changed"] == 1
    with _connection() as conn:
        after = _mapping(folder)
        assert after["inode"] != before["inode"]
        assert after["document_id"] != before["document_id"]
        assert store.search_lexical(conn, folder["scope"], "other", 5)


@requires_sqlite_vec
def test_content_identical_touch_updates_metadata_without_reembedding(
    rag_home, stub_embeddings, monkeypatch
):
    source, folder = _folder(rag_home)
    path = source / "notes.txt"
    path.write_text("stable searchable text", encoding = "utf-8")
    assert _run(folder["id"])["status"] == "completed"
    before = _mapping(folder)
    assert before["content_hash"]

    os.utime(path, ns = (path.stat().st_atime_ns, path.stat().st_mtime_ns + 1_000_000))
    monkeypatch.setattr(
        folder_sync.ingestion,
        "start_ingestion",
        lambda *args, **kwargs: pytest.fail("content-identical touch was re-ingested"),
    )
    result = _run(folder["id"])
    assert result["status"] == "completed"
    assert result["changed"] == 0
    with _connection() as conn:
        after = _shared_setup_1(conn, folder)
        assert after["document_id"] == before["document_id"]
        assert after["mtime_ns"] != before["mtime_ns"]
        assert store.search_lexical(conn, folder["scope"], "stable", 5)


@requires_sqlite_vec
def test_sync_requests_are_atomically_deduplicated_and_history_is_pruned(rag_home, monkeypatch):
    _, folder = _folder(rag_home)
    barrier = threading.Barrier(3)
    results = []

    def request():
        barrier.wait()
        results.append(folder_sync.request_sync(folder["id"]))

    threads = [threading.Thread(target = request) for _ in range(2)]
    for thread in threads:
        thread.start()
    barrier.wait()
    for thread in threads:
        thread.join()
    assert len(set(results)) == 1
    folder_sync._enqueue_periodic()

    with _connection() as conn:
        assert (
            conn.execute(
                "SELECT COUNT(*) AS n FROM linked_folder_sync_jobs "
                "WHERE folder_id=? AND status IN ('pending','running')",
                (folder["id"],),
            ).fetchone()["n"]
            == 1
        )
        conn.execute(
            "UPDATE linked_folder_sync_jobs SET status='completed', completed_at=created_at"
        )
        conn.commit()

    monkeypatch.setattr(folder_sync.config, "FOLDER_JOB_HISTORY_LIMIT", 1)
    active = folder_sync.request_sync(folder["id"])
    with _connection() as conn:
        terminal_count = conn.execute(
            "SELECT COUNT(*) AS n FROM linked_folder_sync_jobs "
            "WHERE status IN ('completed','failed')"
        ).fetchone()["n"]
        assert terminal_count <= 1
        assert (
            conn.execute(
                "SELECT id FROM linked_folder_sync_jobs WHERE status='pending'"
            ).fetchone()["id"]
            == active
        )


@requires_sqlite_vec
def test_rebuild_requested_during_running_sync_queues_a_successor(rag_home):
    _, folder = _folder(rag_home)
    sync_job = folder_sync.request_sync(folder["id"])
    with _connection() as conn:
        conn.execute("UPDATE linked_folder_sync_jobs SET status='running' WHERE id=?", (sync_job,))
        conn.commit()

    assert folder_sync.request_sync(folder["id"], rebuild = True) == sync_job
    folder_sync.reconcile_folder(sync_job)

    with _connection() as conn:
        successor = conn.execute(
            "SELECT * FROM linked_folder_sync_jobs WHERE folder_id=? AND status='pending'",
            (folder["id"],),
        ).fetchone()
        assert successor is not None
        assert successor["id"] != sync_job
        assert successor["kind"] == "rebuild"


@requires_sqlite_vec
def test_requested_rebuild_promotes_an_intervening_pending_sync(rag_home):
    _, folder = _folder(rag_home)
    completed = folder_sync.request_sync(folder["id"])
    with _connection() as conn:
        conn.execute(
            "UPDATE linked_folder_sync_jobs SET status='completed', successor_kind='rebuild' "
            "WHERE id=?",
            (completed,),
        )
        pending = "intervening-sync"
        conn.execute(
            "INSERT INTO linked_folder_sync_jobs"
            "(id, folder_id, kind, status, stage, created_at) "
            "VALUES(?,?,'sync','pending','queued',?)",
            (pending, folder["id"], folder_sync._now()),
        )
        conn.commit()

    folder_sync._queue_successor(completed)
    with _connection() as conn:
        successor = conn.execute(
            "SELECT kind, successor_kind FROM linked_folder_sync_jobs WHERE id=?", (pending,)
        ).fetchone()
        assert tuple(successor) == ("rebuild", None)
        assert (
            conn.execute(
                "SELECT successor_kind FROM linked_folder_sync_jobs WHERE id=?", (completed,)
            ).fetchone()["successor_kind"]
            is None
        )


@requires_sqlite_vec
def test_pending_rebuild_promotion_clears_a_recovered_successor_flag(rag_home):
    _, folder = _folder(rag_home)
    job_id = folder_sync.request_sync(folder["id"])
    with _connection() as conn:
        conn.execute(
            "UPDATE linked_folder_sync_jobs SET successor_kind='rebuild' WHERE id=?", (job_id,)
        )
        conn.commit()

    assert folder_sync.request_sync(folder["id"], rebuild = True) == job_id
    with _connection() as conn:
        job = conn.execute(
            "SELECT kind, successor_kind FROM linked_folder_sync_jobs WHERE id=?", (job_id,)
        ).fetchone()
        assert tuple(job) == ("rebuild", None)


@requires_sqlite_vec
def test_startup_recovers_terminal_rebuild_handoff(rag_home):
    _, folder = _folder(rag_home)
    completed = folder_sync.request_sync(folder["id"])
    with _connection() as conn:
        conn.execute(
            "UPDATE linked_folder_sync_jobs SET status='completed', successor_kind='rebuild', "
            "completed_at=created_at WHERE id=?",
            (completed,),
        )
        conn.commit()

    folder_sync._recover_startup_state()

    with _connection() as conn:
        successor = conn.execute(
            "SELECT * FROM linked_folder_sync_jobs WHERE folder_id=? AND status='pending'",
            (folder["id"],),
        ).fetchone()
        assert successor is not None
        assert successor["kind"] == "rebuild"
        assert (
            conn.execute(
                "SELECT successor_kind FROM linked_folder_sync_jobs WHERE id=?", (completed,)
            ).fetchone()["successor_kind"]
            is None
        )


@requires_sqlite_vec
def test_global_folder_list_resolves_scope_name(rag_home, monkeypatch):
    from routes.rag import list_linked_folders
    from storage import studio_db

    monkeypatch.setattr(studio_db, "list_chat_projects", lambda **kwargs: [])

    with _connection() as conn:
        store.create_kb(conn, name = "Knowledge One", kb_id = "kb1")
    source = rag_home / "source"
    source.mkdir()
    folder_sync.create_folder(scope_type = "knowledge_base", scope_id = "kb1", path = str(source))
    result = list_linked_folders(scope_type = None, scope_id = None, subject = "test")
    assert result["linkedFolders"][0]["scopeName"] == "Knowledge One"


@requires_sqlite_vec
def test_unexpected_reconcile_failure_resets_folder_status(rag_home, monkeypatch):
    _, folder = _folder(rag_home)
    job_id = folder_sync.request_sync(folder["id"])
    with _connection() as conn:
        conn.execute("UPDATE linked_folders SET status='syncing' WHERE id=?", (folder["id"],))
        conn.commit()
    monkeypatch.setattr(
        folder_sync,
        "_reconcile_folder",
        lambda value: (_ for _ in ()).throw(RuntimeError("unexpected")),
    )
    folder_sync.reconcile_folder(job_id)
    current = folder_sync.get_folder(folder["id"])
    assert current["status"] == "error"
    assert current["last_error"] == "unexpected"


@requires_sqlite_vec
def test_reconcile_errors_do_not_persist_native_paths(rag_home, monkeypatch):
    source, folder = _folder(rag_home)
    private_path = source / "private" / "notes.txt"
    monkeypatch.setattr(
        folder_sync,
        "_scan",
        lambda *args: (_ for _ in ()).throw(OSError(f"cannot read {private_path}")),
    )

    result = _run(folder["id"])
    current = folder_sync.get_folder(folder["id"])
    assert result["status"] == "failed"
    assert str(source) not in result["error"]
    assert str(source) not in current["last_error"]
    assert "<native_path>" in result["error"]


@requires_sqlite_vec
def test_shutdown_requeues_a_scan_before_it_mutates_mappings(rag_home, monkeypatch):
    source, folder = _folder(rag_home)
    (source / "notes.txt").write_text("pending shutdown", encoding = "utf-8")
    original_scan = folder_sync._scan

    def stop_after_scan(*args, **kwargs):
        result = original_scan(*args, **kwargs)
        folder_sync._stop.set()
        return result

    monkeypatch.setattr(folder_sync, "_scan", stop_after_scan)
    try:
        job_id = folder_sync.request_sync(folder["id"])
        folder_sync.reconcile_folder(job_id)
        result = folder_sync.get_job(job_id)
    finally:
        folder_sync._stop.clear()

    assert result["status"] == "pending"
    assert result["stage"] == "queued"
    with _connection() as conn:
        assert (
            conn.execute(
                "SELECT 1 FROM linked_folder_files WHERE folder_id=?", (folder["id"],)
            ).fetchone()
            is None
        )


def test_start_auto_sync_queues_replacement_for_retired_live_worker(monkeypatch):
    blocker = threading.Event()
    released = threading.Event()

    monkeypatch.setattr(folder_sync.rag_db, "RAG_AVAILABLE", True)
    monkeypatch.setattr(folder_sync.rag_db, "rag_available", lambda: True)
    monkeypatch.setattr(folder_sync, "_recover_startup_state", lambda: None)
    monkeypatch.setattr(folder_sync, "_enqueue_periodic", lambda: None)
    monkeypatch.setattr(folder_sync, "_next_job", lambda: None)

    def parked():
        blocker.wait()
        released.set()

    thread = threading.Thread(target = parked)
    thread.start()
    original_thread = folder_sync._thread
    original_thread_stop = folder_sync._thread_stop
    original_stop = folder_sync._stop.is_set()
    folder_sync._worker_lock.acquire()
    try:
        folder_sync._thread = thread
        folder_sync._thread_stop = threading.Event()
        folder_sync._thread_stop.set()
        folder_sync._stop.set()
        assert folder_sync.start_auto_sync() is True
        assert thread.is_alive()
        assert folder_sync._thread is not thread
        assert folder_sync._thread.is_alive()
    finally:
        blocker.set()
        thread.join(timeout = 1)
        folder_sync._worker_lock.release()
        folder_sync.stop_auto_sync(timeout = 1)
        if not original_stop:
            folder_sync._stop.clear()
        folder_sync._thread = original_thread
        folder_sync._thread_stop = original_thread_stop
    assert released.is_set()


def test_start_auto_sync_skips_runtime_unavailable_rag(monkeypatch):
    monkeypatch.setattr(folder_sync.rag_db, "RAG_AVAILABLE", True)
    monkeypatch.setattr(folder_sync.rag_db, "rag_available", lambda: False)
    monkeypatch.setattr(
        folder_sync.threading,
        "Thread",
        lambda *args, **kwargs: pytest.fail("worker must not be created"),
    )

    assert folder_sync.start_auto_sync() is False


def test_start_auto_sync_launches_worker_after_transient_database_error(monkeypatch):
    created = []

    class FakeThread:
        def __init__(self, *args, **kwargs):
            self.started = False
            created.append(self)

        def start(self):
            self.started = True

        def is_alive(self):
            return self.started

    def unavailable_while_locked():
        raise sqlite3.OperationalError("database is locked")

    original_thread = folder_sync._thread
    original_thread_stop = folder_sync._thread_stop
    original_stop = folder_sync._stop.is_set()
    monkeypatch.setattr(folder_sync.rag_db, "rag_available", unavailable_while_locked)
    monkeypatch.setattr(folder_sync, "account_thread", FakeThread)
    folder_sync._thread = None
    folder_sync._thread_stop = None
    folder_sync._stop.clear()
    try:
        assert folder_sync.start_auto_sync() is True
        assert len(created) == 1
        assert created[0].started is True
    finally:
        if original_stop:
            folder_sync._stop.set()
        else:
            folder_sync._stop.clear()
        folder_sync._thread = original_thread
        folder_sync._thread_stop = original_thread_stop


def test_worker_reconciles_retired_scopes_before_scheduling(monkeypatch):
    stop = threading.Event()
    calls = []

    def project_exists(project_id):
        return project_id == "project"

    monkeypatch.setattr(folder_sync, "_recover_startup_state", lambda: calls.append("jobs"))
    monkeypatch.setattr(
        folder_sync,
        "reconcile_retired_scopes",
        lambda callback: calls.append(("scopes", callback is project_exists)),
    )

    def enqueue():
        calls.append("periodic")
        stop.set()

    monkeypatch.setattr(folder_sync, "_enqueue_periodic", enqueue)

    try:
        folder_sync._worker(stop, project_exists)
    finally:
        del folder_sync._worker_state.stop_event

    assert calls == ["jobs", ("scopes", True), "periodic"]


@requires_sqlite_vec
def test_unlink_does_not_wait_to_signal_a_locally_syncing_folder(rag_home):
    _, folder = _folder(rag_home)
    deleted = threading.Event()

    with folder_sync._folder_lock(folder["id"]):
        thread = threading.Thread(
            target = lambda: (folder_sync.delete_folder(folder["id"]), deleted.set())
        )
        thread.start()
        thread.join(timeout = 1)

    assert deleted.is_set()
    assert folder_sync.get_folder(folder["id"]) is None


@requires_sqlite_vec
def test_unlink_keeps_snapshot_cleanup_retryable(rag_home, stub_embeddings, monkeypatch):
    source, folder = _folder(rag_home)
    (source / "notes.txt").write_text("durable unlink", encoding = "utf-8")
    assert _run(folder["id"])["status"] == "completed"
    with _connection() as conn:
        document = conn.execute(
            "SELECT id, stored_path FROM documents WHERE linked_folder_id=?",
            (folder["id"],),
        ).fetchone()
    original_remove = folder_sync._remove_retired_snapshot
    monkeypatch.setattr(
        folder_sync,
        "_remove_retired_snapshot",
        lambda path: (_ for _ in ()).throw(OSError("snapshot is busy")),
    )

    with pytest.raises(OSError, match = "snapshot is busy"):
        folder_sync.delete_folder(folder["id"])

    assert folder_sync.get_folder(folder["id"])["status"] == "retired"
    with _connection() as conn:
        assert store.get_document(conn, document["id"]) is not None
    assert os.path.exists(document["stored_path"])

    monkeypatch.setattr(folder_sync, "_remove_retired_snapshot", original_remove)
    assert folder_sync.delete_folder(folder["id"]) is True
    assert folder_sync.get_folder(folder["id"]) is None
    assert not os.path.exists(document["stored_path"])


@requires_sqlite_vec
def test_unlink_waits_for_a_foreign_sync_lease(rag_home):
    folder, job_id, job_leases = _shared_setup_5(rag_home)
    with _connection() as conn:
        conn.execute("UPDATE linked_folder_sync_jobs SET status='running' WHERE id=?", (job_id,))
        conn.execute(
            "INSERT INTO rag_job_leases(kind, job_id, owner_id, expires_at) "
            "VALUES(?,?,'foreign','9999-12-31')",
            (job_leases.FOLDER_SYNC, job_id),
        )
        conn.commit()

    deletion = threading.Thread(target = folder_sync.delete_folder, args = (folder["id"],))
    deletion.start()
    deadline = time.time() + 2
    while time.time() < deadline and folder_sync.get_folder(folder["id"])["status"] != "retired":
        time.sleep(0.01)
    assert deletion.is_alive()
    with _connection() as conn:
        conn.execute("UPDATE rag_job_leases SET expires_at='2000-01-01' WHERE job_id=?", (job_id,))
        conn.commit()
    deletion.join(2)
    assert not deletion.is_alive()
    assert folder_sync.get_folder(folder["id"]) is None


def test_project_delete_runs_before_best_effort_rag_cleanup(monkeypatch):
    from routes import chat_history

    project = {
        "id": "p1",
        "name": "Project",
        "createdAt": 1,
        "updatedAt": 1,
    }
    calls = []
    monkeypatch.setattr(chat_history, "get_chat_project", lambda project_id: project)
    monkeypatch.setattr(chat_history, "list_chat_threads", lambda **kwargs: [])

    def delete(*args, **kwargs):
        calls.append(("delete", threading.get_ident()))
        return project

    def cleanup(project_id):
        calls.append(("cleanup", threading.get_ident(), project_id))
        raise sqlite3.OperationalError("database is busy")

    monkeypatch.setattr(chat_history, "delete_chat_project", delete)
    monkeypatch.setattr(chat_history, "_delete_project_rag_sources", cleanup)

    event_loop_thread = threading.get_ident()
    result = asyncio.run(
        chat_history.delete_project("p1", SimpleNamespace(), current_subject = "test")
    )

    assert result.id == "p1"
    assert [call[0] for call in calls] == ["delete", "cleanup"]
    assert all(call[1] != event_loop_thread for call in calls)
    assert calls[1][2] == "p1"


def test_project_post_commit_file_failure_still_retires_rag(monkeypatch):
    from routes import chat_history

    project = {"id": "p1", "name": "Project", "createdAt": 1, "updatedAt": 1}
    owner_exists = True
    calls = []

    def get_project(project_id):
        return project if owner_exists else None

    def delete(*args, **kwargs):
        nonlocal owner_exists
        calls.append("delete")
        owner_exists = False
        raise OSError("workspace cleanup failed")

    def cleanup(project_id):
        calls.append(f"cleanup:{project_id}")

    monkeypatch.setattr(chat_history, "get_chat_project", get_project)
    monkeypatch.setattr(chat_history, "list_chat_threads", lambda **kwargs: [])
    monkeypatch.setattr(chat_history, "delete_chat_project", delete)
    monkeypatch.setattr(chat_history, "_delete_project_rag_sources", cleanup)

    with pytest.raises(OSError, match = "workspace cleanup failed"):
        asyncio.run(chat_history.delete_project("p1", SimpleNamespace(), current_subject = "test"))

    assert calls == ["delete", "cleanup:p1"]


@requires_sqlite_vec
def test_project_cleanup_persists_retirement_when_rag_is_unavailable(rag_home, monkeypatch):
    from routes import chat_history

    source = rag_home / "unavailable-project"
    source.mkdir()
    folder = folder_sync.create_folder(scope_type = "project", scope_id = "p1", path = str(source))
    monkeypatch.setattr(rag_db, "rag_available", lambda: False)

    chat_history._delete_project_rag_sources("p1")

    with _connection(metadata = True) as metadata:
        retired = metadata.execute(
            "SELECT purged_at FROM linked_folder_retired_scopes WHERE scope=?",
            (store.project_scope("p1"),),
        ).fetchone()
        persisted = metadata.execute(
            "SELECT auto_sync, status FROM linked_folders WHERE id=?", (folder["id"],)
        ).fetchone()
    assert retired is not None
    assert retired["purged_at"] is None
    assert dict(persisted) == {"auto_sync": 0, "status": "retired"}


@requires_sqlite_vec
def test_startup_retires_and_deletes_an_orphaned_project_scope(rag_home, stub_embeddings):
    scope = store.project_scope("deleted-project")
    source = rag_home / "deleted-project"
    source.mkdir()
    (source / "notes.txt").write_text("managed snapshot", encoding = "utf-8")
    folder = folder_sync.create_folder(
        scope_type = "project", scope_id = "deleted-project", path = str(source)
    )
    assert _run(folder["id"])["status"] == "completed"
    with _connection() as conn:
        document = conn.execute(
            "SELECT id, stored_path FROM documents WHERE scope=?", (scope,)
        ).fetchone()
    assert document is not None
    assert os.path.isfile(document["stored_path"])

    reconciled = folder_sync.reconcile_retired_scopes(lambda project_id: False)

    assert reconciled == {"retired": [scope], "deleted": [scope], "restored": []}
    assert folder_sync.get_folder(folder["id"]) is None
    assert folder_sync.scope_retired(scope) is True
    with _connection() as conn:
        assert conn.execute("SELECT 1 FROM documents WHERE scope=?", (scope,)).fetchone() is None
        tombstone = conn.execute(
            "SELECT purged_at FROM linked_folder_retired_scopes WHERE scope=?", (scope,)
        ).fetchone()
    assert tombstone["purged_at"] is not None
    assert not os.path.exists(document["stored_path"])


@requires_sqlite_vec
def test_retired_scope_waits_for_manual_ingestion_before_purging(
    rag_home, stub_embeddings, monkeypatch
):
    from core.rag import ingestion
    from utils.paths import ensure_dir, rag_uploads_root

    scope = store.project_scope("uploading-project")
    upload = ensure_dir(rag_uploads_root()) / "in-flight.txt"
    upload.write_text("durable in-flight words", encoding = "utf-8")
    parsing = threading.Event()
    release = threading.Event()
    original_parse = ingestion.parsers.parse

    def blocked_parse(path):
        parsing.set()
        assert release.wait(5)
        return original_parse(path)

    monkeypatch.setattr(ingestion.parsers, "parse", blocked_parse)
    document_id, job_id = ingestion.start_ingestion(
        scope, None, None, upload.name, str(upload), project_id = "uploading-project"
    )
    assert parsing.wait(5)
    folder_sync.retire_scope(scope)
    assert folder_sync.delete_retired_scope(scope) is False

    release.set()
    deadline = time.time() + 5
    while time.time() < deadline and ingestion.get_job_status(job_id)["status"] != "completed":
        time.sleep(0.05)
    while time.time() < deadline and not folder_sync.delete_retired_scope(scope):
        time.sleep(0.05)

    assert folder_sync.scope_retired(scope) is True
    with _connection() as conn:
        assert store.get_document(conn, document_id) is None
        assert conn.execute("SELECT 1 FROM ingestion_jobs WHERE id=?", (job_id,)).fetchone() is None
        tombstone = conn.execute(
            "SELECT purged_at FROM linked_folder_retired_scopes WHERE scope=?", (scope,)
        ).fetchone()
    assert tombstone["purged_at"] is not None
    assert not upload.exists()


@requires_sqlite_vec
def test_retired_scope_cleanup_keeps_retry_state_when_file_removal_fails(
    rag_home, stub_embeddings, monkeypatch
):
    scope = store.project_scope("retry-project")
    source = rag_home / "retry-project"
    source.mkdir()
    (source / "notes.txt").write_text("managed snapshot", encoding = "utf-8")
    folder = folder_sync.create_folder(
        scope_type = "project", scope_id = "retry-project", path = str(source)
    )
    assert _run(folder["id"])["status"] == "completed"
    folder_sync.retire_scope(scope)
    monkeypatch.setattr(
        folder_sync,
        "_remove_retired_snapshot",
        lambda path: (_ for _ in ()).throw(OSError("snapshot is busy")),
    )

    with pytest.raises(OSError, match = "snapshot is busy"):
        folder_sync.delete_retired_scope(scope)

    assert folder_sync.scope_retired(scope) is True
    assert folder_sync.get_folder(folder["id"])["status"] == "retired"
    with _connection() as conn:
        assert (
            conn.execute("SELECT 1 FROM documents WHERE scope=?", (scope,)).fetchone() is not None
        )
        tombstone = conn.execute(
            "SELECT purged_at FROM linked_folder_retired_scopes WHERE scope=?", (scope,)
        ).fetchone()
    assert tombstone["purged_at"] is None


@requires_sqlite_vec
def test_project_writer_contention_does_not_retire_a_live_project(rag_home, monkeypatch):
    from routes import chat_history
    from storage import studio_db

    project = studio_db.upsert_chat_project(
        {
            "id": "p1",
            "name": "Project",
            "createdAt": 1,
            "updatedAt": 1,
        }
    )
    source = rag_home / "locked-project-delete"
    source.mkdir()
    folder = folder_sync.create_folder(
        scope_type = "project", scope_id = project["id"], path = str(source)
    )
    blocker = studio_db.get_connection()
    original_get_connection = studio_db.get_connection

    def short_timeout_connection(*args, **kwargs):
        conn = original_get_connection()
        conn.execute("PRAGMA busy_timeout = 10")
        return conn

    blocker.execute("BEGIN IMMEDIATE")
    monkeypatch.setattr(studio_db, "get_connection", short_timeout_connection)
    try:
        with pytest.raises(sqlite3.OperationalError, match = "database is locked"):
            asyncio.run(
                chat_history.delete_project(
                    project["id"], SimpleNamespace(), current_subject = "test"
                )
            )
        assert folder_sync.scope_retired(store.project_scope(project["id"])) is False
        assert folder_sync.get_folder(folder["id"])["status"] == folder["status"]
    finally:
        blocker.rollback()
        blocker.close()


def test_project_upload_cleans_saved_file_when_scope_retires_after_save(rag_home, monkeypatch):
    from routes import rag as rag_routes
    from storage import studio_db
    from utils.paths import ensure_dir, rag_uploads_root

    project_id = "project"
    scope = store.project_scope(project_id)
    saved_path = ensure_dir(rag_uploads_root()) / "race.txt"
    retired = False

    def resolve_upload(*args, **kwargs):
        nonlocal retired
        saved_path.write_text("saved", encoding = "utf-8")
        retired = True
        return str(saved_path), "race.txt", "0" * 64

    monkeypatch.setattr(rag_routes.rag_db, "rag_available", lambda: True)
    monkeypatch.setattr(studio_db, "get_chat_project", lambda value: {"id": value})
    monkeypatch.setattr(
        rag_routes.folder_sync,
        "scope_retired",
        lambda value: value == scope and retired,
    )
    monkeypatch.setattr(rag_routes, "_resolve_document_upload", resolve_upload)
    monkeypatch.setattr(
        rag_routes.ingestion,
        "start_ingestion",
        lambda *args, **kwargs: pytest.fail("retired project upload must not ingest"),
    )

    with pytest.raises(Exception) as exc_info:
        rag_routes.upload_project_document(project_id, subject = "test")

    assert getattr(exc_info.value, "status_code", None) == 409
    assert not saved_path.exists()


@requires_sqlite_vec
@pytest.mark.parametrize("scope_type", ["knowledge_base", "project"])
def test_upload_rechecks_owner_after_saving_file(rag_home, monkeypatch, scope_type):
    from routes import rag as rag_routes
    from storage import studio_db
    from utils.paths import ensure_dir, rag_uploads_root

    owner_id = "owner"
    owner_exists = True
    saved_path = ensure_dir(rag_uploads_root()) / f"missing-{scope_type}.txt"

    def resolve_upload(*args, **kwargs):
        nonlocal owner_exists
        saved_path.write_text("saved", encoding = "utf-8")
        owner_exists = False
        return str(saved_path), saved_path.name, "0" * 64

    monkeypatch.setattr(rag_routes.rag_db, "rag_available", lambda: True)
    monkeypatch.setattr(rag_routes.folder_sync, "scope_retired", lambda scope: False)
    monkeypatch.setattr(rag_routes, "_resolve_document_upload", resolve_upload)
    monkeypatch.setattr(
        rag_routes.ingestion,
        "start_ingestion",
        lambda *args, **kwargs: pytest.fail("an ownerless upload must not ingest"),
    )
    if scope_type == "knowledge_base":
        monkeypatch.setattr(
            rag_routes.store,
            "get_kb",
            lambda conn, value: {"id": value} if owner_exists else None,
        )
        upload = partial(rag_routes.upload_kb_document, owner_id, subject = "test")
    else:
        monkeypatch.setattr(
            studio_db,
            "get_chat_project",
            lambda value: {"id": value} if owner_exists else None,
        )
        upload = partial(rag_routes.upload_project_document, owner_id, subject = "test")

    with pytest.raises(Exception) as exc_info:
        upload()

    assert getattr(exc_info.value, "status_code", None) == 404
    assert not saved_path.exists()


@pytest.mark.parametrize("scope_type", ["knowledge_base", "project"])
def test_linked_folder_rechecks_owner_after_resolving_lease(rag_home, monkeypatch, scope_type):
    from fastapi import HTTPException
    from routes import rag as rag_routes

    owner_exists = True

    def resolve_path(lease):
        nonlocal owner_exists
        owner_exists = False
        return str(rag_home), (rag_home.stat().st_dev, rag_home.stat().st_ino)

    def require_owner(kind, owner_id):
        if not owner_exists:
            raise HTTPException(status_code = 404, detail = "Owner not found")

    monkeypatch.setattr(rag_routes, "_resolve_linked_folder_path", resolve_path)
    monkeypatch.setattr(rag_routes, "_require_scope_owner", require_owner)
    monkeypatch.setattr(
        rag_routes.folder_sync,
        "create_folder_with_sync",
        lambda **kwargs: pytest.fail("an ownerless folder must not be linked"),
    )

    with pytest.raises(HTTPException) as exc_info:
        rag_routes._create_linked_folder(
            scope_type,
            "owner",
            rag_routes.LinkFolderRequest(nativePathLease = "lease"),
        )

    assert exc_info.value.status_code == 404


@requires_sqlite_vec
def test_project_rag_cleanup_atomically_removes_retired_scope(rag_home):
    from routes import chat_history

    scope = store.project_scope("project")
    folders = []
    for name in ("first", "second"):
        source = rag_home / name
        source.mkdir()
        folders.append(
            folder_sync.create_folder(scope_type = "project", scope_id = "project", path = str(source))
        )
    chat_history._delete_project_rag_sources("project")

    assert folder_sync.list_folders(scope) == []
    assert folder_sync.scope_retired(scope) is True
    replacement = rag_home / "replacement"
    replacement.mkdir()
    with pytest.raises(ValueError, match = "no longer exists"):
        folder_sync.create_folder(
            scope_type = "project",
            scope_id = "project",
            path = str(replacement),
        )


@requires_sqlite_vec
def test_kb_deletion_retries_retired_scope_cleanup_after_failure(
    rag_home, stub_embeddings, monkeypatch
):
    rag_routes = _shared_setup_4()
    folders = []
    for name in ("kb-first", "kb-second"):
        source = rag_home / name
        source.mkdir()
        folders.append(
            folder_sync.create_folder(
                scope_type = "knowledge_base", scope_id = "knowledge", path = str(source)
            )
        )
    (rag_home / "kb-first" / "notes.txt").write_text("managed snapshot", encoding = "utf-8")
    assert _run(folders[0]["id"])["status"] == "completed"
    with _connection() as conn:
        document = conn.execute(
            "SELECT id, stored_path FROM documents WHERE linked_folder_id=?", (folders[0]["id"],)
        ).fetchone()
        stored_path = document["stored_path"]
    assert os.path.isfile(stored_path)
    original_cleanup = folder_sync.delete_retired_scope
    monkeypatch.setattr(
        folder_sync,
        "delete_retired_scope",
        lambda scope, **kwargs: (_ for _ in ()).throw(sqlite3.OperationalError("database is busy")),
    )
    assert rag_routes.delete_knowledge_base("knowledge", subject = "test") == {"ok": True}

    remaining = folder_sync.list_folders(store.kb_scope("knowledge"))
    assert {folder["id"] for folder in remaining} == {folder["id"] for folder in folders}
    assert {folder["status"] for folder in remaining} == {"retired"}
    assert folder_sync.scope_retired(store.kb_scope("knowledge")) is True
    assert os.path.exists(stored_path)
    assert rag_routes.list_kb_documents("knowledge", subject = "test") == {"documents": []}
    assert rag_routes.list_all_uploaded_documents(subject = "test") == {"documents": []}
    with pytest.raises(Exception) as exc_info:
        rag_routes.search(
            rag_routes.SearchRequest(query = "managed", kb_id = "knowledge", mode = "lexical"),
            subject = "test",
        )
    assert getattr(exc_info.value, "status_code", None) == 404
    with _connection() as conn:
        assert (
            conn.execute(
                "SELECT 1 FROM documents WHERE scope=?", (store.kb_scope("knowledge"),)
            ).fetchone()
            is not None
        )
        assert store.all_chunks_for_scope(conn, store.kb_scope("knowledge")) == []
        assert store.scope_token_estimate(conn, store.kb_scope("knowledge")) == 0
    monkeypatch.setattr(folder_sync, "delete_retired_scope", original_cleanup)

    reconciled = folder_sync.reconcile_retired_scopes(lambda project_id: False)

    assert reconciled == {
        "retired": [],
        "deleted": [store.kb_scope("knowledge")],
        "restored": [],
    }
    assert folder_sync.list_folders(store.kb_scope("knowledge")) == []
    assert folder_sync.scope_retired(store.kb_scope("knowledge")) is True
    assert not os.path.exists(stored_path)


@requires_sqlite_vec
def test_kb_deletion_rolls_back_scope_before_any_folder_cleanup_on_failure(rag_home, monkeypatch):
    rag_routes = _shared_setup_4()
    source = rag_home / "failed-kb-delete"
    source.mkdir()
    folder = folder_sync.create_folder(
        scope_type = "knowledge_base",
        scope_id = "knowledge",
        path = str(source),
        auto_sync = False,
    )
    cleaned = []
    monkeypatch.setattr(
        rag_routes.store,
        "delete_kb",
        lambda *args, **kwargs: (_ for _ in ()).throw(sqlite3.OperationalError("database is busy")),
    )
    monkeypatch.setattr(
        rag_routes.folder_sync,
        "delete_folder",
        lambda folder_id: cleaned.append(folder_id),
    )

    with pytest.raises(sqlite3.OperationalError, match = "database is busy"):
        rag_routes.delete_knowledge_base("knowledge", subject = "test")

    assert cleaned == []
    assert folder_sync.scope_retired(store.kb_scope("knowledge")) is False
    restored = folder_sync.get_folder(folder["id"])
    assert restored["auto_sync"] == folder["auto_sync"]
    assert restored["status"] == folder["status"]
    with _connection() as conn:
        assert store.get_kb(conn, "knowledge") is not None


@requires_sqlite_vec
def test_kb_writer_contention_cannot_commit_retirement_without_deletion(rag_home, monkeypatch):
    rag_routes = _shared_setup_4()
    source = rag_home / "locked-kb-delete"
    source.mkdir()
    folder = folder_sync.create_folder(
        scope_type = "knowledge_base", scope_id = "knowledge", path = str(source)
    )
    blocker = rag_db.get_metadata_connection()
    original_get_connection = rag_db.get_connection

    def short_timeout_connection(*args, **kwargs):
        conn = original_get_connection()
        conn.execute("PRAGMA busy_timeout = 10")
        return conn

    blocker.execute("BEGIN IMMEDIATE")
    monkeypatch.setattr(rag_db, "get_connection", short_timeout_connection)
    try:
        with pytest.raises(sqlite3.OperationalError, match = "database is locked"):
            rag_routes.delete_knowledge_base("knowledge", subject = "test")
        assert (
            blocker.execute("SELECT 1 FROM knowledge_bases WHERE id='knowledge'").fetchone()
            is not None
        )
        assert (
            blocker.execute(
                "SELECT 1 FROM linked_folder_retired_scopes WHERE scope=?",
                (store.kb_scope("knowledge"),),
            ).fetchone()
            is None
        )
        persisted = blocker.execute(
            "SELECT auto_sync, status FROM linked_folders WHERE id=?", (folder["id"],)
        ).fetchone()
        assert dict(persisted) == {"auto_sync": folder["auto_sync"], "status": folder["status"]}
    finally:
        blocker.rollback()
        blocker.close()


@requires_sqlite_vec
def test_kb_upload_rejects_retired_scope_before_saving(rag_home, monkeypatch):
    rag_routes = _shared_setup_4()
    folder_sync.retire_scope(store.kb_scope("knowledge"))
    monkeypatch.setattr(
        rag_routes,
        "_resolve_document_upload",
        lambda *args, **kwargs: pytest.fail("retired KB upload must be rejected before saving"),
    )

    with pytest.raises(Exception) as exc_info:
        rag_routes.upload_kb_document("knowledge", subject = "test")
    assert getattr(exc_info.value, "status_code", None) == 409


def test_preview_containment_is_component_aware(rag_home):
    from routes.rag import _is_managed_preview_path
    from utils.paths import ensure_dir, rag_uploads_root

    uploads = ensure_dir(rag_uploads_root())
    inside = uploads / "doc.txt"
    inside.write_text("inside", encoding = "utf-8")
    prefix_sibling = uploads.parent / f"{uploads.name}-evil" / "doc.txt"
    prefix_sibling.parent.mkdir()
    prefix_sibling.write_text("outside", encoding = "utf-8")

    assert _is_managed_preview_path(str(inside))
    assert not _is_managed_preview_path(str(prefix_sibling))


@requires_sqlite_vec
def test_unrelated_ingest_failure_still_removes_deleted_sources(
    rag_home, stub_embeddings, monkeypatch
):
    folder, source = _shared_setup_3(rag_home)
    (source / "poison.txt").write_text("never indexes", encoding = "utf-8")
    real_start = folder_sync.ingestion.start_ingestion
    monkeypatch.setattr(
        folder_sync.ingestion,
        "start_ingestion",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("embed unavailable"))
        if args[3] == "poison.txt"
        else real_start(*args, **kwargs),
    )

    assert _run(folder["id"])["deleted"] == 0
    result = _run(folder["id"])

    assert result["status"] == "failed"
    assert result["deleted"] == 1
    assert "poison.txt" in result["error"]
    with _connection() as conn:
        paths = {
            row["relative_path"]
            for row in conn.execute(
                "SELECT relative_path FROM linked_folder_files WHERE folder_id=?", (folder["id"],)
            )
        }
        assert paths == {"keep.txt"}
        assert not store.search_lexical(conn, folder["scope"], "removable", 5)


@requires_sqlite_vec
def test_sync_requested_during_a_running_sync_queues_a_successor(rag_home):
    _, folder = _folder(rag_home)
    running = folder_sync.request_sync(folder["id"])
    with _connection() as conn:
        conn.execute("UPDATE linked_folder_sync_jobs SET status='running' WHERE id=?", (running,))
        conn.commit()

    assert folder_sync.request_sync(folder["id"]) == running
    folder_sync.reconcile_folder(running)

    successor = _row(
        "SELECT id, kind FROM linked_folder_sync_jobs WHERE folder_id=? AND status='pending'",
        (folder["id"],),
    )
    assert successor is not None
    assert successor["id"] != running
    assert successor["kind"] == "sync"


@requires_sqlite_vec
def test_a_queued_rebuild_is_not_downgraded_by_a_later_sync_request(rag_home):
    _, folder = _folder(rag_home)
    running = folder_sync.request_sync(folder["id"])
    with _connection() as conn:
        conn.execute("UPDATE linked_folder_sync_jobs SET status='running' WHERE id=?", (running,))
        conn.commit()

    folder_sync.request_sync(folder["id"], rebuild = True)
    folder_sync.request_sync(folder["id"])

    assert (
        _row("SELECT successor_kind FROM linked_folder_sync_jobs WHERE id=?", (running,))[
            "successor_kind"
        ]
        == "rebuild"
    )


def test_failure_summary_names_the_files_and_caps_the_list():
    assert folder_sync._failure_summary([]) is None
    assert folder_sync._failure_summary(["b.txt", "a.txt"]) == (
        "2 file(s) could not be indexed (a.txt, b.txt)"
    )
    summary = folder_sync._failure_summary([f"f{index}.txt" for index in range(6)])
    assert summary.startswith("6 file(s) could not be indexed (f0.txt, f1.txt, f2.txt and 3 more)")


@requires_sqlite_vec
def test_a_rewritten_rename_retains_the_prior_document_until_it_reindexes(
    rag_home, stub_embeddings, monkeypatch
):
    source, folder = _folder(rag_home)
    original = source / "report.txt"
    original.write_text("durable travelling words", encoding = "utf-8")
    assert _run(folder["id"])["status"] == "completed"

    renamed = source / "report-final.txt"
    renamed.write_text("rewritten content that fails", encoding = "utf-8")
    original.unlink()
    _shared_setup_2(monkeypatch)

    result = _run(folder["id"])

    assert result["status"] == "failed"
    assert result["deleted"] == 0
    with _connection() as conn:
        assert store.search_lexical(conn, folder["scope"], "travelling", 5)


@requires_sqlite_vec
def test_an_unreadable_file_stops_withholding_removals_after_one_pass(
    rag_home, stub_embeddings, monkeypatch
):
    folder, source = _shared_setup_3(rag_home)
    (source / "unreadable.txt").write_text("cannot be copied", encoding = "utf-8")
    monkeypatch.setattr(
        folder_sync,
        "_snapshot",
        lambda *args, **kwargs: (_ for _ in ()).throw(OSError("source unreadable")),
    )

    assert _run(folder["id"])["deleted"] == 0
    assert _run(folder["id"])["deleted"] == 1
    with _connection() as conn:
        assert not store.search_lexical(conn, folder["scope"], "removable", 5)


@requires_sqlite_vec
def test_a_failing_file_that_keeps_changing_cannot_block_removals(
    rag_home, stub_embeddings, monkeypatch
):
    folder, source = _shared_setup_3(rag_home)
    churn = source / "churn.txt"
    _shared_setup_2(monkeypatch)
    churn.write_text("attempt one", encoding = "utf-8")
    assert _run(folder["id"])["deleted"] == 0
    churn.write_text("attempt two, a different size entirely", encoding = "utf-8")

    assert _run(folder["id"])["deleted"] == 1
    with _connection() as conn:
        assert not store.search_lexical(conn, folder["scope"], "removable", 5)


@requires_sqlite_vec
def test_job_events_emits_a_keepalive_while_a_job_is_quiet(rag_home, monkeypatch):
    _, folder = _folder(rag_home)
    job_id = folder_sync.request_sync(folder["id"])
    monkeypatch.setattr(folder_sync, "_JOB_EVENT_KEEPALIVE_S", 0.0)
    monkeypatch.setattr(folder_sync.time, "sleep", lambda _seconds: None)

    events = []
    for event in folder_sync.job_events(job_id):
        events.append(event)
        if len(events) == 3:
            break

    assert events[0] is not None
    assert events[1:] == [None, None]


@requires_sqlite_vec
def test_a_project_recreated_during_delete_keeps_its_rag_scope(rag_home, monkeypatch):
    from routes import chat_history

    scope = store.project_scope("p1")
    monkeypatch.setattr(chat_history, "get_chat_project", lambda project_id: {"id": project_id})

    chat_history._delete_project_rag_sources("p1")

    assert folder_sync.scope_retired(scope) is False


@requires_sqlite_vec
def test_the_purge_is_skipped_for_a_project_recreated_after_the_ownership_check(
    rag_home, monkeypatch
):
    from routes import chat_history

    scope = store.project_scope("p1")
    source = rag_home / "relinked-by-the-new-project"
    source.mkdir()
    seen = {"checks": 0}

    def recreated_after_the_check(project_id):
        seen["checks"] += 1
        return None if seen["checks"] == 1 else {"id": project_id}

    folder = folder_sync.create_folder(scope_type = "project", scope_id = "p1", path = str(source))
    monkeypatch.setattr(chat_history, "get_chat_project", recreated_after_the_check)

    chat_history._delete_project_rag_sources("p1")

    survivor = folder_sync.get_folder(folder["id"])
    assert survivor is not None
    assert (survivor["status"], survivor["auto_sync"], survivor["last_error"]) == (
        folder["status"],
        folder["auto_sync"],
        None,
    )
    assert seen["checks"] == 2
    assert folder_sync.scope_retired(scope) is False


@requires_sqlite_vec
def test_a_project_recreated_before_the_purge_keeps_a_usable_rag_scope(rag_home, monkeypatch):
    """A recreate between the last owner check and the purge must not lock RAG out (#10567)."""
    from routes import chat_history
    from storage import studio_db

    project_id = "p1"
    scope = store.project_scope(project_id)
    source = rag_home / "before-delete"
    source.mkdir()
    folder_sync.create_folder(scope_type = "project", scope_id = project_id, path = str(source))
    owner = {"row": None}

    def current_owner(pid):
        return owner["row"]

    real_purge = folder_sync.delete_retired_scope

    def recreate_then_purge(purged_scope, **kwargs):
        owner["row"] = studio_db.upsert_chat_project(
            {
                "id": project_id,
                "name": "Recreated",
                "createdAt": 1,
                "updatedAt": 1,
            }
        )
        return real_purge(purged_scope, **kwargs)

    monkeypatch.setattr(chat_history, "get_chat_project", current_owner)
    monkeypatch.setattr(folder_sync, "delete_retired_scope", recreate_then_purge)

    chat_history._delete_project_rag_sources(project_id)

    assert owner["row"] is not None, "the project was never recreated, so this proves nothing"
    assert folder_sync.scope_retired(scope) is False
    with _connection() as conn:
        tombstone = conn.execute(
            "SELECT 1 FROM linked_folder_retired_scopes WHERE scope=?", (scope,)
        ).fetchone()
    assert tombstone is None
    replacement = rag_home / "after-recreate"
    replacement.mkdir()
    linked = folder_sync.create_folder(
        scope_type = "project",
        scope_id = project_id,
        path = str(replacement),
    )
    assert linked["status"] == "pending"


@requires_sqlite_vec
def test_upsert_still_returns_when_rag_unretire_cannot_write(rag_home, monkeypatch):
    """A locked rag.db must not fail a project whose Studio row already committed."""
    from storage import studio_db

    project_id = "p-locked"
    scope = store.project_scope(project_id)
    source = rag_home / "locked-rag"
    source.mkdir()
    folder_sync.create_folder(scope_type = "project", scope_id = project_id, path = str(source))
    folder_sync.retire_scope(scope)
    folder_sync.delete_retired_scope(scope)
    assert folder_sync.scope_retired(scope) is True

    def boom(purged_scope):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(folder_sync, "unretire_scope", boom)
    saved = studio_db.upsert_chat_project(
        {
            "id": project_id,
            "name": "Locked RAG",
            "createdAt": 1,
            "updatedAt": 1,
        }
    )
    assert saved["id"] == project_id
    assert studio_db.get_chat_project(project_id) is not None


@requires_sqlite_vec
def test_upsert_clears_a_tombstone_even_when_the_studio_row_already_existed(rag_home):
    """A leftover tombstone must not depend on the pre-upsert existing snapshot."""
    from storage import studio_db

    project_id = "p-existing"
    scope = store.project_scope(project_id)
    studio_db.upsert_chat_project(
        {
            "id": project_id,
            "name": "First",
            "createdAt": 1,
            "updatedAt": 1,
        }
    )
    folder_sync.retire_scope(scope)
    folder_sync.delete_retired_scope(scope)
    assert folder_sync.scope_retired(scope) is True

    studio_db.upsert_chat_project(
        {
            "id": project_id,
            "name": "Second",
            "createdAt": 2,
            "updatedAt": 2,
        }
    )
    assert folder_sync.scope_retired(scope) is False


@requires_sqlite_vec
def test_late_upload_after_unretire_is_the_live_projects(rag_home, monkeypatch):
    """A same-id recreate reopens the scope; while ownerless the tombstone still refuses."""
    from routes import chat_history, rag as rag_routes
    from storage import studio_db
    from utils.paths import ensure_dir, rag_uploads_root

    project_id = "p-late-upload"
    scope = store.project_scope(project_id)
    studio_db.upsert_chat_project(
        {
            "id": project_id,
            "name": "Live",
            "createdAt": 1,
            "updatedAt": 1,
        }
    )
    source = rag_home / "live-scope"
    source.mkdir()
    folder_sync.create_folder(scope_type = "project", scope_id = project_id, path = str(source))
    assert folder_sync.scope_retired(scope) is False

    studio_db.delete_chat_project(project_id)
    chat_history._delete_project_rag_sources(project_id)
    assert folder_sync.scope_retired(scope) is True

    ingested = []
    saved_path = ensure_dir(rag_uploads_root()) / "late.txt"

    def resolve_upload(*args, **kwargs):
        saved_path.write_text("saved", encoding = "utf-8")
        return str(saved_path), "late.txt", "0" * 64

    def capture_ingest(*args, **kwargs):
        ingested.append(kwargs.get("project_id") or project_id)
        return "doc-late", "job-late"

    monkeypatch.setattr(rag_routes.rag_db, "rag_available", lambda: True)
    monkeypatch.setattr(rag_routes, "_resolve_document_upload", resolve_upload)
    monkeypatch.setattr(rag_routes.ingestion, "start_ingestion", capture_ingest)

    with pytest.raises(Exception) as exc_info:
        rag_routes.upload_project_document(project_id, subject = "test")
    assert getattr(exc_info.value, "status_code", None) == 404
    assert ingested == []

    with monkeypatch.context() as patched:
        patched.setattr(studio_db, "get_chat_project", lambda value: {"id": value})
        with pytest.raises(Exception) as retired_exc:
            rag_routes.upload_project_document(project_id, subject = "test")
        assert getattr(retired_exc.value, "status_code", None) == 409
        assert ingested == []
        assert not saved_path.exists()

    replacement = rag_home / "before-unretire"
    replacement.mkdir()
    with pytest.raises(ValueError, match = "no longer exists"):
        folder_sync.create_folder(scope_type = "project", scope_id = project_id, path = str(replacement))

    studio_db.upsert_chat_project(
        {
            "id": project_id,
            "name": "Recreated",
            "createdAt": 2,
            "updatedAt": 2,
        }
    )
    assert folder_sync.scope_retired(scope) is False

    uploaded = rag_routes.upload_project_document(project_id, subject = "test")
    assert uploaded == {"documentId": "doc-late", "jobId": "job-late", "filename": "late.txt"}
    assert ingested == [project_id]

    relinked = rag_home / "after-unretire"
    relinked.mkdir()
    linked = folder_sync.create_folder(
        scope_type = "project", scope_id = project_id, path = str(relinked)
    )
    assert linked["status"] == "pending"

    studio_db.delete_chat_project(project_id)
    chat_history._delete_project_rag_sources(project_id)
    assert folder_sync.scope_retired(scope) is True
    with pytest.raises(Exception) as second_exc:
        rag_routes.upload_project_document(project_id, subject = "test")
    assert getattr(second_exc.value, "status_code", None) == 404
    assert ingested == [project_id]

    studio_db._unretire_project_rag_scope(project_id)
    assert folder_sync.scope_retired(scope) is True


@requires_sqlite_vec
def test_reconciliation_restores_a_scope_whose_project_came_back(rag_home):
    scope = store.project_scope("p1")
    source = rag_home / "recreated-project"
    source.mkdir()
    folder_sync.create_folder(scope_type = "project", scope_id = "p1", path = str(source))
    folder_sync.retire_scope(scope)
    assert folder_sync.scope_retired(scope) is True

    result = folder_sync.reconcile_retired_scopes(lambda project_id: project_id == "p1")

    assert result["restored"] == [scope]
    assert result["deleted"] == []
    assert folder_sync.scope_retired(scope) is False


@requires_sqlite_vec
def test_periodic_retirement_checks_ownership_under_the_scope_lock(rag_home):
    scope = store.project_scope("p1")
    source = rag_home / "recreated-under-lock"
    source.mkdir()
    folder = folder_sync.create_folder(scope_type = "project", scope_id = "p1", path = str(source))
    held = []

    def project_exists(project_id):
        # create_folder and upload admission take this lock, so a recreated project keeps its folders.
        lock = folder_sync._scope_lock(scope)
        acquired = []
        probe = threading.Thread(target = lambda: acquired.append(lock.acquire(blocking = False)))
        probe.start()
        probe.join()
        held.append(not acquired[0])
        return True

    result = folder_sync.reconcile_retired_scopes(project_exists)

    assert held and all(held)
    assert result["retired"] == []
    assert folder_sync.scope_retired(scope) is False
    current = folder_sync.get_folder(folder["id"])
    assert current["status"] == folder["status"]
    assert current["auto_sync"] == folder["auto_sync"]


@requires_sqlite_vec
def test_retirement_leaves_a_folder_linked_after_the_ownership_check(rag_home):
    scope = store.project_scope("p1")
    source = rag_home / "before-check"
    source.mkdir()
    existing = folder_sync.create_folder(scope_type = "project", scope_id = "p1", path = str(source))
    owned = folder_sync.linked_folder_ids(scope)
    later = rag_home / "after-check"
    later.mkdir()
    fresh = folder_sync.create_folder(scope_type = "project", scope_id = "p1", path = str(later))

    folder_sync.retire_scope(scope, owned)

    assert folder_sync.get_folder(existing["id"])["status"] == "retired"
    survivor = folder_sync.get_folder(fresh["id"])
    assert survivor["status"] == fresh["status"]
    assert survivor["auto_sync"] == fresh["auto_sync"]
    assert survivor["last_error"] is None


@requires_sqlite_vec
def test_the_ownership_bound_survives_a_clock_that_cannot_separate_the_two(rag_home, monkeypatch):
    """Windows clocks tick about 15.6 ms, so two links can share a timestamp."""
    scope = store.project_scope("p1")
    monkeypatch.setattr(folder_sync, "_now", lambda: "2026-01-01T00:00:00+00:00")
    for name in ("before-check", "after-check"):
        (rag_home / name).mkdir()
    existing = folder_sync.create_folder(
        scope_type = "project", scope_id = "p1", path = str(rag_home / "before-check")
    )
    owned = folder_sync.linked_folder_ids(scope)
    fresh = folder_sync.create_folder(
        scope_type = "project", scope_id = "p1", path = str(rag_home / "after-check")
    )
    assert existing["created_at"] == fresh["created_at"]

    folder_sync.retire_scope(scope, owned)

    assert folder_sync.get_folder(existing["id"])["status"] == "retired"
    assert folder_sync.get_folder(fresh["id"])["status"] == fresh["status"]


@requires_sqlite_vec
def test_an_empty_ownership_snapshot_retires_nothing_but_still_tombstones(rag_home):
    """`None` means no bound; `[]` means the check saw no folders, and is not the same thing."""
    scope = store.project_scope("p1")
    (rag_home / "linked-late").mkdir()
    fresh = folder_sync.create_folder(
        scope_type = "project", scope_id = "p1", path = str(rag_home / "linked-late")
    )

    folder_sync.retire_scope(scope, [])

    assert folder_sync.scope_retired(scope) is True
    assert folder_sync.get_folder(fresh["id"])["status"] == fresh["status"]


@requires_sqlite_vec
def test_the_ownership_bound_is_applied_past_the_sqlite_parameter_cap(rag_home, monkeypatch):
    """A scope with more folders than SQLite takes host parameters still retires all of them."""
    scope = store.project_scope("p1")
    monkeypatch.setattr(folder_sync, "_ID_CHUNK", 3)
    folders = []
    for index in range(7):
        source = rag_home / f"folder-{index}"
        source.mkdir()
        folders.append(
            folder_sync.create_folder(scope_type = "project", scope_id = "p1", path = str(source))
        )
    owned = folder_sync.linked_folder_ids(scope)
    assert len(owned) == len(folders)

    folder_sync.retire_scope(scope, owned)

    assert [folder_sync.get_folder(f["id"])["status"] for f in folders] == ["retired"] * 7


@requires_sqlite_vec
def test_the_ownership_snapshot_survives_an_unloadable_vector_extension(rag_home, monkeypatch):
    """Retirement already runs without sqlite-vec loaded, so the snapshot must too."""
    scope = store.project_scope("p1")
    source = rag_home / "linked"
    source.mkdir()
    folder = folder_sync.create_folder(scope_type = "project", scope_id = "p1", path = str(source))

    def unavailable():
        raise sqlite3.OperationalError("cannot load sqlite-vec")

    # Scoped, not monkeypatch.undo(): rag_home patches through the same fixture.
    with monkeypatch.context() as no_vec:
        no_vec.setattr(folder_sync.rag_db, "get_connection", unavailable)
        owned = folder_sync.linked_folder_ids(scope)
        folder_sync.retire_scope(scope, owned)

    assert owned == [folder["id"]]
    assert folder_sync.get_folder(folder["id"])["status"] == "retired"


def _spy_on_encode(monkeypatch) -> list[list[str]]:
    from core.rag import embeddings

    calls: list[list[str]] = []
    original = embeddings.encode

    def spy(texts, **kwargs):
        calls.append(list(texts))
        return original(texts, **kwargs)

    monkeypatch.setattr(embeddings, "encode", spy)
    return calls


def _chunk_texts(document_id: str) -> list[str]:
    with _connection() as conn:
        rows = conn.execute(
            "SELECT text FROM chunks WHERE document_id=? ORDER BY chunk_index", (document_id,)
        ).fetchall()
    return [r["text"] for r in rows]


def _vectors(document_id: str) -> dict[str, bytes]:
    with _connection() as conn:
        rows = conn.execute(
            "SELECT chunk_id, embedding FROM chunks_vec WHERE chunk_id LIKE ?",
            (f"{document_id}:%",),
        ).fetchall()
    return {row["chunk_id"].rsplit(":", 1)[1]: bytes(row["embedding"]) for row in rows}


@requires_sqlite_vec
def test_identical_linked_files_copy_one_embedding_instead_of_reembedding(
    rag_home, stub_embeddings, monkeypatch
):
    calls = _spy_on_encode(monkeypatch)
    source, folder = _folder(rag_home)
    (source / "a.txt").write_text("shared duplicate content", encoding = "utf-8")
    (source / "b.txt").write_text("shared duplicate content", encoding = "utf-8")
    (source / "c.txt").write_text("shared duplicate content", encoding = "utf-8")
    (source / "d.txt").write_text("a distinct different body", encoding = "utf-8")

    result = _run(folder["id"])
    assert result["status"] == "completed"
    assert result["added"] == 4

    embedded_texts = [text for call in calls for text in call]
    assert embedded_texts.count("shared duplicate content") == 1
    assert embedded_texts.count("a distinct different body") == 1

    with _connection() as conn:
        rows = conn.execute(
            "SELECT * FROM linked_folder_files WHERE folder_id=?", (folder["id"],)
        ).fetchall()
        assert len(rows) == 4
        by_rel = {row["relative_path"]: dict(row) for row in rows}
        documents = {
            rel: store.get_document(conn, row["document_id"]) for rel, row in by_rel.items()
        }
        assert len({d["id"] for d in documents.values()}) == 4
        for rel, doc in documents.items():
            assert doc["linked_relative_path"] == rel
        assert len({d["stored_path"] for d in documents.values()}) == 4

        donor = documents["a.txt"]
        assert donor["num_chunks"] > 0
        for rel in ("b.txt", "c.txt"):
            copy = documents[rel]
            assert copy["num_chunks"] == donor["num_chunks"]
            assert _chunk_texts(copy["id"]) == _chunk_texts(donor["id"])
            assert _vectors(copy["id"]) == _vectors(donor["id"])

        hits = store.search_lexical(conn, folder["scope"], "shared", 10)
        hit_doc_ids = {chunk_id.rsplit(":", 1)[0] for chunk_id, _ in hits}
        assert hit_doc_ids == {
            documents["a.txt"]["id"],
            documents["b.txt"]["id"],
            documents["c.txt"]["id"],
        }


@requires_sqlite_vec
def test_deleting_a_reused_copy_leaves_its_siblings_intact(rag_home, stub_embeddings):
    source, folder = _folder(rag_home)
    (source / "a.txt").write_text("shared duplicate content", encoding = "utf-8")
    (source / "b.txt").write_text("shared duplicate content", encoding = "utf-8")
    (source / "c.txt").write_text("shared duplicate content", encoding = "utf-8")
    assert _run(folder["id"])["status"] == "completed"

    with _connection() as conn:
        before = {
            row["relative_path"]: row["document_id"]
            for row in conn.execute(
                "SELECT * FROM linked_folder_files WHERE folder_id=?", (folder["id"],)
            ).fetchall()
        }
    survivors = {"a.txt": before["a.txt"], "c.txt": before["c.txt"]}
    deleted_id = before["b.txt"]

    (source / "b.txt").unlink()
    result = _run(folder["id"])
    assert result["status"] == "completed"
    assert result["deleted"] == 1

    with _connection() as conn:
        remaining = {
            row["relative_path"]
            for row in conn.execute(
                "SELECT relative_path FROM linked_folder_files WHERE folder_id=?", (folder["id"],)
            ).fetchall()
        }
        assert remaining == {"a.txt", "c.txt"}
        assert store.get_document(conn, deleted_id) is None
        assert (
            conn.execute(
                "SELECT COUNT(*) AS n FROM chunks WHERE document_id=?", (deleted_id,)
            ).fetchone()["n"]
            == 0
        )
        assert (
            conn.execute(
                "SELECT COUNT(*) AS n FROM chunks_vec WHERE chunk_id LIKE ?", (f"{deleted_id}:%",)
            ).fetchone()["n"]
            == 0
        )
        for doc_id in survivors.values():
            doc = store.get_document(conn, doc_id)
            assert doc is not None and doc["num_chunks"] > 0
            assert _chunk_texts(doc_id)
            assert _vectors(doc_id)
        assert store.search_lexical(conn, folder["scope"], "shared", 10)


@requires_sqlite_vec
def test_rebuild_reembeds_every_file_even_content_identical_ones(
    rag_home, stub_embeddings, monkeypatch
):
    source, folder = _folder(rag_home)
    (source / "a.txt").write_text("shared duplicate content", encoding = "utf-8")
    (source / "b.txt").write_text("shared duplicate content", encoding = "utf-8")
    (source / "c.txt").write_text("shared duplicate content", encoding = "utf-8")
    (source / "d.txt").write_text("a distinct different body", encoding = "utf-8")
    assert _run(folder["id"])["status"] == "completed"

    calls = _spy_on_encode(monkeypatch)
    result = _run(folder["id"], rebuild = True)
    assert result["status"] == "completed"

    embedded_texts = [text for call in calls for text in call]
    assert embedded_texts.count("shared duplicate content") == 3
    assert embedded_texts.count("a distinct different body") == 1


@requires_sqlite_vec
def test_reuse_skips_a_donor_whose_embedding_model_no_longer_matches(
    rag_home, stub_embeddings, monkeypatch
):
    source, folder = _folder(rag_home)
    (source / "a.txt").write_text("shared duplicate content", encoding = "utf-8")
    assert _run(folder["id"])["status"] == "completed"

    with _connection() as conn:
        donor_row = _mapping(folder)
        donor = store.get_document(conn, donor_row["document_id"])
        stale_identity = donor["embedding_model"] + "-stale"
        conn.execute(
            "UPDATE documents SET embedding_model=? WHERE id=?", (stale_identity, donor["id"])
        )
        conn.commit()

    calls = _spy_on_encode(monkeypatch)
    (source / "b.txt").write_text("shared duplicate content", encoding = "utf-8")
    result = _run(folder["id"])
    assert result["status"] == "completed"
    assert result["added"] == 1

    embedded_texts = [text for call in calls for text in call]
    assert "shared duplicate content" in embedded_texts

    with _connection() as conn:
        new_row = conn.execute(
            "SELECT document_id FROM linked_folder_files WHERE folder_id=? AND relative_path='b.txt'",
            (folder["id"],),
        ).fetchone()
        new_doc = store.get_document(conn, new_row["document_id"])
        assert new_doc["id"] != donor["id"]
        assert new_doc["embedding_model"] == donor["embedding_model"]
        assert _vectors(new_doc["id"])


@requires_sqlite_vec
def test_reuse_falls_back_to_a_normal_ingest_when_the_donor_lost_its_vectors(
    rag_home, stub_embeddings, monkeypatch
):
    source, folder = _folder(rag_home)
    (source / "a.txt").write_text("shared duplicate content", encoding = "utf-8")
    assert _run(folder["id"])["status"] == "completed"

    with _connection() as conn:
        donor_id = _mapping(folder)["document_id"]
        conn.execute("DELETE FROM chunks_vec WHERE chunk_id LIKE ?", (f"{donor_id}:%",))
        conn.commit()

    calls = _spy_on_encode(monkeypatch)
    (source / "b.txt").write_text("shared duplicate content", encoding = "utf-8")
    result = _run(folder["id"])
    assert result["status"] == "completed"
    assert result["added"] == 1

    embedded_texts = [text for call in calls for text in call]
    assert "shared duplicate content" in embedded_texts

    with _connection() as conn:
        new_row = conn.execute(
            "SELECT document_id FROM linked_folder_files WHERE folder_id=? AND relative_path='b.txt'",
            (folder["id"],),
        ).fetchone()
        new_doc = store.get_document(conn, new_row["document_id"])
        vecs = _vectors(new_doc["id"])
        assert len(vecs) == new_doc["num_chunks"] > 0


@requires_sqlite_vec
def test_identical_copies_read_the_donor_vectors_by_rowid(rag_home, stub_embeddings, monkeypatch):
    hits = []
    original = store._donor_vectors_by_rowid

    def spy(conn, source, chunk_ids):
        rows = original(conn, source, chunk_ids)
        hits.append(rows is not None)
        return rows

    monkeypatch.setattr(store, "_donor_vectors_by_rowid", spy)
    source, folder = _folder(rag_home)
    for name in ("a.txt", "b.txt", "c.txt"):
        (source / name).write_text("shared duplicate content", encoding = "utf-8")
    assert _run(folder["id"])["status"] == "completed"

    assert hits == [True, True]
    with _connection() as conn:
        ids = [
            r["document_id"]
            for r in conn.execute(
                "SELECT document_id FROM linked_folder_files WHERE folder_id=? ORDER BY relative_path",
                (folder["id"],),
            ).fetchall()
        ]
    assert _vectors(ids[1]) == _vectors(ids[0]) == _vectors(ids[2])


@requires_sqlite_vec
def test_a_stale_rowid_entry_falls_back_to_the_partition_scan(rag_home, stub_embeddings):
    source, folder = _folder(rag_home)
    (source / "a.txt").write_text("shared duplicate content", encoding = "utf-8")
    (source / "d.txt").write_text("a distinct different body", encoding = "utf-8")
    assert _run(folder["id"])["status"] == "completed"

    with _connection() as conn:
        by_rel = {
            r["relative_path"]: r["document_id"]
            for r in conn.execute(
                "SELECT relative_path, document_id FROM linked_folder_files WHERE folder_id=?",
                (folder["id"],),
            ).fetchall()
        }
        other = [
            r["rowid"]
            for r in conn.execute(
                "SELECT rowid FROM chunks_vec WHERE chunk_id LIKE ?", (f"{by_rel['d.txt']}:%",)
            ).fetchall()
        ]
        store._remember_vec_rowids(conn, by_rel["a.txt"], other)

    (source / "b.txt").write_text("shared duplicate content", encoding = "utf-8")
    assert _run(folder["id"])["status"] == "completed"
    with _connection() as conn:
        b_id = conn.execute(
            "SELECT document_id FROM linked_folder_files WHERE folder_id=? AND relative_path='b.txt'",
            (folder["id"],),
        ).fetchone()["document_id"]
    assert _vectors(b_id) == _vectors(by_rel["a.txt"])


@requires_sqlite_vec
def test_donor_vectors_are_read_before_the_write_lock(rag_home, stub_embeddings, monkeypatch):
    in_transaction = []
    original = store._donor_vectors

    def spy(conn, source, chunk_ids):
        in_transaction.append(conn.in_transaction)
        return original(conn, source, chunk_ids)

    monkeypatch.setattr(store, "_donor_vectors", spy)
    source, folder = _folder(rag_home)
    for name in ("a.txt", "b.txt", "c.txt"):
        (source / name).write_text("shared duplicate content", encoding = "utf-8")
    assert _run(folder["id"])["status"] == "completed"
    assert in_transaction == [False, False]


@requires_sqlite_vec
def test_a_vec_table_resized_after_the_prefetch_falls_back_to_a_normal_ingest(
    rag_home, stub_embeddings, monkeypatch
):
    source, folder = _folder(rag_home)
    (source / "a.txt").write_text("shared duplicate content", encoding = "utf-8")
    assert _run(folder["id"])["status"] == "completed"

    original = store.prefetch_donor_vectors

    def resize_after_prefetch(conn, donor):
        rows = original(conn, donor)
        with _connection() as other:
            dim = rag_db.vec_table_dim(other)
            rag_db.ensure_vec(other, dim + 1)
            other.commit()
        return rows

    monkeypatch.setattr(store, "prefetch_donor_vectors", resize_after_prefetch)
    (source / "b.txt").write_text("shared duplicate content", encoding = "utf-8")
    result = _run(folder["id"])
    assert result["status"] == "completed"
    assert result["failed"] == 0
    with _connection() as conn:
        b_id = conn.execute(
            "SELECT document_id FROM linked_folder_files WHERE folder_id=? AND relative_path='b.txt'",
            (folder["id"],),
        ).fetchone()["document_id"]
    assert _vectors(b_id)


@requires_sqlite_vec
def test_unlink_stops_the_document_being_embedded(rag_home, stub_embeddings, monkeypatch):
    """Unlink must not wait for a long embed to finish, then die on a 5 s busy_timeout (#13095)."""
    source, folder = _folder(rag_home)
    (source / "big.txt").write_text(" ".join(f"word{i}" for i in range(200_000)), encoding = "utf-8")
    embedding = threading.Event()
    real_encode = embeddings.encode

    def slow_gpu(texts, **kwargs):
        embedding.set()
        time.sleep(0.25)
        return real_encode(texts, **kwargs)

    monkeypatch.setattr(embeddings, "encode", slow_gpu)
    monkeypatch.setattr(ingestion, "_EMBED_BATCH", 4)
    job_id = folder_sync.request_sync(folder["id"])
    worker = threading.Thread(target = folder_sync.reconcile_folder, args = (job_id,), daemon = True)
    worker.start()
    assert embedding.wait(30), "the document never reached embedding"
    started = time.monotonic()
    assert folder_sync.delete_folder(folder["id"], remove_index = False) is True
    elapsed = time.monotonic() - started
    worker.join(timeout = 60)
    assert not worker.is_alive()
    # The whole document takes ~30 s of embedding here.
    assert elapsed < 8, f"unlink waited {elapsed:.1f}s for the embed"
    assert folder_sync.get_folder(folder["id"]) is None
    assert _row("SELECT 1 FROM ingestion_jobs WHERE status NOT IN ('completed','failed')") is None


@requires_sqlite_vec
def test_periodic_sync_does_not_retry_an_unchanged_failed_file(
    rag_home, stub_embeddings, monkeypatch
):
    """A file that cannot be indexed is retried when it changes or on Sync, not every period (#13095)."""
    source, folder = _folder(rag_home)
    (source / "good.txt").write_text("words to index", encoding = "utf-8")
    bad = source / "bad.txt"
    bad.write_text("   ", encoding = "utf-8")
    attempts = []
    real_start = ingestion.start_ingestion

    def counting(*args, **kwargs):
        attempts.append(kwargs["linked_relative_path"])
        return real_start(*args, **kwargs)

    monkeypatch.setattr(ingestion, "start_ingestion", counting)

    def periodic() -> dict:
        folder_sync._enqueue_periodic()
        job_id = _row(
            "SELECT id FROM linked_folder_sync_jobs WHERE folder_id=? AND status='pending'",
            (folder["id"],),
        )["id"]
        folder_sync.reconcile_folder(job_id)
        return folder_sync.get_job(job_id)

    first = folder_sync.request_sync(folder["id"])
    folder_sync.reconcile_folder(first)
    assert attempts.count("bad.txt") == 1
    assert "bad.txt" in folder_sync.get_job(first)["error"]

    job = periodic()
    assert attempts.count("bad.txt") == 1
    assert job["status"] == "failed" and "bad.txt" in job["error"] and job["failed"] == 1
    assert folder_sync.get_folder(folder["id"])["status"] == "error"

    bad.write_text("     \n\n", encoding = "utf-8")
    periodic()
    assert attempts.count("bad.txt") == 2

    manual = folder_sync.request_sync(folder["id"])
    folder_sync.reconcile_folder(manual)
    assert attempts.count("bad.txt") == 3

    monkeypatch.setattr(folder_sync, "_FAILED_RETRY_S", 0)
    periodic()
    assert attempts.count("bad.txt") == 4
    assert attempts.count("good.txt") == 1


@requires_sqlite_vec
@pytest.mark.parametrize("provider", ["tesseract", "vision"])
def test_periodic_sync_waits_for_ocr_before_retrying_unchanged_scan(
    rag_home, stub_embeddings, monkeypatch, provider
):
    import pymupdf

    from core.rag import captioner, config
    from .test_pdf_local_ocr import scanned_pdf

    source, folder = _folder(rag_home)
    scanned_pdf(source / "scan.pdf")
    (source / "notes.txt").write_text("Searchable text in the same folder", encoding = "utf-8")
    tessdata = None
    attempts = []

    def get_tessdata(*args, **kwargs):
        if tessdata is None:
            raise RuntimeError("No tessdata specified and Tesseract is not installed")
        return str(tessdata)

    def recognize(page, **kwargs):
        attempts.append(page.number + 1)
        get_tessdata()
        page.insert_text((72, 130), "Scanned invoice zebra-42")
        return page.get_textpage()

    monkeypatch.setattr(pymupdf, "get_tessdata", get_tessdata)
    monkeypatch.setattr(pymupdf.Page, "get_textpage_ocr", recognize)
    monkeypatch.setattr(captioner, "vision_endpoint", lambda: None)
    monkeypatch.setattr(config, "OCR_SCANNED", True)
    monkeypatch.setattr(config, "OCR_MAX_PAGES", 1)
    monkeypatch.setattr(config, "CAPTION_IMAGES", False)

    def periodic():
        folder_sync._enqueue_periodic()
        job_id = _row(
            "SELECT id FROM linked_folder_sync_jobs WHERE folder_id=? AND status='pending'",
            (folder["id"],),
        )["id"]
        folder_sync.reconcile_folder(job_id)
        return folder_sync.get_job(job_id)

    first = _run(folder["id"])
    assert first["status"] == "failed"
    assert first["added"] == 1
    assert attempts == [1]

    with monkeypatch.context() as clock:
        clock.setattr(folder_sync, "_FAILED_RETRY_S", 0)
        expired = periodic()
    assert expired["status"] == "failed"
    assert expired["failed"] == 1
    assert attempts == [1]

    if provider == "tesseract":
        tessdata = rag_home / "tessdata"
        tessdata.mkdir()
    else:
        monkeypatch.setattr(captioner, "vision_endpoint", lambda: ("http://unused", "local"))
        monkeypatch.setattr(captioner, "_ocr_one", lambda *args: "Scanned invoice zebra-42")
    assert periodic()["status"] == "completed"
    assert attempts == ([1, 1] if provider == "tesseract" else [1])
    with _connection() as conn:
        assert store.search_lexical(conn, folder["scope"], "zebra", 5)


@requires_sqlite_vec
def test_a_partly_read_scan_is_read_again_once_ocr_can_read_it(
    rag_home, stub_embeddings, monkeypatch
):
    from core.rag import captioner, config, pdf_ocr
    from .test_pdf_local_ocr import scanned_pdf

    monkeypatch.setattr(config, "OCR_SCANNED", True)
    monkeypatch.setattr(config, "CAPTION_IMAGES", False)
    monkeypatch.setattr(captioner, "vision_endpoint", lambda: None)
    monkeypatch.setattr(pdf_ocr, "local_ocr_configured", lambda: False)
    monkeypatch.setattr(pdf_ocr, "ocr_pages", lambda *a, **kw: {})
    source, folder = _folder(rag_home)
    scanned_pdf(source / "mixed.pdf", mixed = True)
    reads = []
    parse = ingestion.parsers.parse
    monkeypatch.setattr(ingestion.parsers, "parse", lambda path: reads.append(path) or parse(path))

    def sync():
        assert _run(folder["id"])["status"] == "completed"
        return len(reads)

    assert sync() == 1
    assert sync() == 1
    monkeypatch.setattr(captioner, "vision_endpoint", lambda: ("http://unused", "local"))
    monkeypatch.setattr(captioner, "_ocr_one", lambda *a: None)
    assert sync() == 2
    assert sync() == 2
    with _connection() as conn:
        assert store.search_lexical(conn, folder["scope"], "quokka", 5)


def test_recent_scan_failure_keeps_its_retry_window_when_ocr_comes_and_goes():
    import json

    from core.rag import pdf_ocr

    error = str(pdf_ocr.unreadable_pages_error([2]))
    entry = {"sig": [1, 2, 3, 4], "at": time.time(), "error": error}
    folder = {"failed_files": json.dumps({"scan.pdf": entry})}

    unavailable = folder_sync._load_failed(folder, lambda: False)
    assert unavailable == {"scan.pdf": entry}
    folder["failed_files"] = json.dumps(unavailable)
    assert folder_sync._load_failed(folder, lambda: True) == {"scan.pdf": entry}

    expired = {**entry, "at": time.time() - folder_sync._FAILED_RETRY_S - 1}
    folder["failed_files"] = json.dumps({"scan.pdf": expired})
    waiting = folder_sync._load_failed(folder, lambda: False)
    assert waiting == {"scan.pdf": {**expired, "waiting_for_ocr": True}}
    folder["failed_files"] = json.dumps(waiting)
    assert folder_sync._load_failed(folder, lambda: True) == {}


def test_an_unlink_cancel_only_reaches_its_own_account():
    from utils.account_context import AccountContext, run_as

    other = AccountContext("account-b", "b")
    folder_sync.request_cancel("shared-id")
    try:
        assert folder_sync.is_cancel_requested("shared-id")
        assert not run_as(other, folder_sync.is_cancel_requested, "shared-id")
    finally:
        folder_sync.clear_cancel("shared-id")


@requires_sqlite_vec
def test_a_folder_of_small_files_embeds_across_documents(rag_home, stub_embeddings, monkeypatch):
    """A vault of one-chunk notes paid one encode call per file before (#16715)."""
    monkeypatch.setattr(embeddings, "batches_across_documents", lambda model_name = None: True)
    source, folder = _folder(rag_home)
    for i in range(12):
        (source / f"note-{i:02d}.md").write_text(f"note {i} searchable words", encoding = "utf-8")
    monkeypatch.setattr(folder_sync.config, "FOLDER_INGEST_WORKERS", 2)
    batches = []
    real_encode = embeddings.encode
    lock = threading.Lock()

    def recording(texts, **kwargs):
        with lock:
            batches.append(len(texts))
        # An instant stub finishes each file before the coordinator snapshots the next one.
        time.sleep(0.5)
        return real_encode(texts, **kwargs)

    monkeypatch.setattr(embeddings, "encode", recording)

    assert _run(folder["id"])["status"] == "completed"

    assert sum(batches) == 12, batches
    assert len(batches) < 12, batches
    assert max(batches) > 1, batches
    with _connection() as conn:
        assert (
            conn.execute(
                "SELECT COUNT(*) AS count FROM linked_folder_files WHERE folder_id=?",
                (folder["id"],),
            ).fetchone()["count"]
            == 12
        )
        for i in range(12):
            assert store.search_lexical(conn, folder["scope"], f"note {i}", 5)


@requires_sqlite_vec
def test_large_files_stay_within_the_parse_workers(rag_home, stub_embeddings, monkeypatch):
    """Only small files queue past the workers; big ones would hold snapshots and chunks."""
    monkeypatch.setattr(embeddings, "batches_across_documents", lambda model_name = None: True)
    source, folder = _folder(rag_home)
    for i in range(8):
        (source / f"doc-{i}.txt").write_text(f"document {i} words", encoding = "utf-8")
    monkeypatch.setattr(folder_sync.config, "FOLDER_INGEST_WORKERS", 2)
    # Every file in this folder counts as large.
    monkeypatch.setattr(folder_sync.config, "FOLDER_INGEST_BATCH_FILE_BYTES", 1)
    in_flight = {"now": 0, "peak": 0}
    lock = threading.Lock()
    real_start = ingestion.start_ingestion

    def watched(*args, **kwargs):
        with lock:
            in_flight["now"] += 1
            in_flight["peak"] = max(in_flight["peak"], in_flight["now"])
        try:
            return real_start(*args, **kwargs)
        finally:
            with lock:
                in_flight["now"] -= 1

    monkeypatch.setattr(folder_sync.ingestion, "start_ingestion", watched)

    assert _run(folder["id"])["status"] == "completed"

    assert in_flight["peak"] <= 2, in_flight
    with _connection() as conn:
        assert (
            conn.execute(
                "SELECT COUNT(*) AS count FROM linked_folder_files WHERE folder_id=?",
                (folder["id"],),
            ).fetchone()["count"]
            == 8
        )


def _index_rows(folder: dict) -> dict:
    with _connection() as conn:
        names = {r["id"]: r["filename"] for r in conn.execute("SELECT id, filename FROM documents")}

        def rows(sql):
            return sorted(
                (names[chunk_id.rpartition(":")[0]], chunk_id.rpartition(":")[2], *rest)
                for chunk_id, *rest in conn.execute(sql)
            )

        return {
            "documents": sorted(names.values()),
            "chunks": rows("SELECT id, text, scope FROM chunks"),
            "fts": rows("SELECT chunk_id, text, scope FROM chunks_fts"),
            "vec": rows("SELECT chunk_id, scope, embedding FROM chunks_vec"),
            "found": sorted(
                names[hit[0].rpartition(":")[0]]
                for hit in store.search_lexical(conn, folder["scope"], "shared", 50)
            ),
            "snapshots": sorted(
                names[r["id"]]
                for r in conn.execute("SELECT id, stored_path FROM documents")
                if os.path.isfile(r["stored_path"])
            ),
        }


def _count_document_scans(monkeypatch) -> list:
    scans = []
    real = rag_db._delete_documents_chunks

    def counted(conn, document_ids, **kwargs):
        ids = list(document_ids)
        left = [
            i
            for i in ids
            if conn.execute("SELECT 1 FROM chunks WHERE document_id=?", (i,)).fetchone()
        ]
        if left:
            scans.append(left)
        return real(conn, ids, **kwargs)

    monkeypatch.setattr(rag_db, "_delete_documents_chunks", counted)
    return scans


@requires_sqlite_vec
@pytest.mark.parametrize("hints", ["current", "wrong", "none"])
def test_a_sync_scans_the_index_once_for_all_its_replaced_and_removed_files(
    rag_home, stub_embeddings, monkeypatch, hints
):
    source, folder = _folder(rag_home)
    for n in range(12):
        (source / f"{n:02}.txt").write_text(f"shared text number{n}", encoding = "utf-8")
    assert _run(folder["id"])["added"] == 12
    for n in range(5):
        (source / f"{n:02}.txt").write_text(f"shared words, edited{n}", encoding = "utf-8")
    for n in range(5, 10):
        (source / f"{n:02}.txt").unlink()
    if hints != "current":

        def stale(conn, scope):
            return {
                r["id"]: [1] if hints == "wrong" else []
                for r in conn.execute("SELECT id FROM documents")
            }

        monkeypatch.setattr(store, "fts_rowids_by_document", stale)
        monkeypatch.setattr(store, "vec_rowids_by_document", stale)
    scans = _count_document_scans(monkeypatch)
    job = _run(folder["id"])
    assert (job["status"], job["changed"], job["deleted"]) == ("completed", 5, 5)
    # The first delete scans; "wrong" is right for the one document that owns row 1.
    assert len(scans) == 1 if hints == "current" else len(scans) >= 9
    left = [f"{n:02}.txt" for n in (*range(5), 10, 11)]
    rows = _index_rows(folder)
    assert rows["documents"] == rows["found"] == rows["snapshots"] == left
    for table in ("chunks", "fts", "vec"):
        assert [row[0] for row in rows[table]] == left
    assert [row[2] for row in rows["chunks"]] == [
        *(f"shared words, edited{n}" for n in range(5)),
        "shared text number10",
        "shared text number11",
    ]
    assert len(os.listdir(os.path.dirname(_stored_path(folder, "10.txt")))) == len(left)


@requires_sqlite_vec
@pytest.mark.parametrize(("files", "reads"), [(2, 0), (3, 1)])
def test_a_sync_reads_the_rowids_only_where_that_is_cheaper(
    rag_home, stub_embeddings, monkeypatch, files, reads
):
    source, folder = _folder(rag_home)
    for n in range(4):
        (source / f"{n}.txt").write_text(f"shared text number{n}", encoding = "utf-8")
    assert _run(folder["id"])["added"] == 4
    (source / "0.txt").write_text("shared words, edited", encoding = "utf-8")
    for n in range(1, files):
        (source / f"{n}.txt").unlink()
    read = []
    real = store.vec_rowids_by_document
    monkeypatch.setattr(
        store, "vec_rowids_by_document", lambda *args: read.append(1) or real(*args)
    )
    scans = _count_document_scans(monkeypatch)
    job = _run(folder["id"])
    assert (job["status"], job["changed"], job["deleted"]) == ("completed", 1, files - 1)
    assert (len(read), len(scans)) == (reads, files if not reads else 1)
    assert _index_rows(folder)["documents"] == ["0.txt", *(f"{n}.txt" for n in range(files, 4))]


def _stored_path(folder: dict, rel: str) -> str:
    return _row(
        "SELECT d.stored_path FROM documents d JOIN linked_folder_files ff ON ff.document_id=d.id "
        "WHERE ff.folder_id=? AND ff.relative_path=?",
        (folder["id"], rel),
    )["stored_path"]


@requires_sqlite_vec
def test_a_sync_stopped_between_removals_keeps_the_rest_searchable(
    rag_home, stub_embeddings, monkeypatch
):
    source, folder = _folder(rag_home)
    names = [f"{n}.txt" for n in range(6)]
    for name in names:
        (source / name).write_text(f"shared text {name}", encoding = "utf-8")
    assert _run(folder["id"])["added"] == 6
    for name in names[:5]:
        (source / name).unlink()
    real = folder_sync._delete_mapping
    removed = []

    def cancel_after_three(folder_id, rel, *args):
        real(folder_id, rel, *args)
        removed.append(rel)
        if len(removed) == 3:
            folder_sync.request_cancel(folder_id)

    monkeypatch.setattr(folder_sync, "_delete_mapping", cancel_after_three)
    try:
        assert _run(folder["id"])["status"] == "cancelled"
    finally:
        folder_sync.clear_cancel(folder["id"])
    rows = _index_rows(folder)
    assert removed == names[:3]
    assert rows["documents"] == rows["found"] == rows["snapshots"] == names[3:]
    assert [r[0] for r in rows["vec"]] == [r[0] for r in rows["fts"]] == names[3:]
    assert _run(folder["id"])["deleted"] == 2
    assert _index_rows(folder)["documents"] == names[5:]
