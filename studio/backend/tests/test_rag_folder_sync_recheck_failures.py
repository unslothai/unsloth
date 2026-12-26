# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Files a linked folder cannot copy are not opened, or not logged, again on every pass (#26520)."""

from __future__ import annotations

import json
import logging
import sqlite3

import pytest

from core.rag import config, embeddings, folder_sync
from routes.rag import _folder_job_view, _folder_view
from storage import rag_db

pytestmark = pytest.mark.skipif(not rag_db.RAG_AVAILABLE, reason = "sqlite-vec is not installed")

LIMIT = 1024


@pytest.fixture
def linked(rag_home, stub_embeddings, monkeypatch):
    monkeypatch.setattr(config, "MAX_UPLOAD_BYTES", LIMIT)
    source = rag_home / "source"
    source.mkdir()
    folder = folder_sync.create_folder(
        scope_type = "project", scope_id = "p1", path = str(source), name = "Docs"
    )
    return source, folder


@pytest.fixture
def opened(monkeypatch):
    paths: list[str] = []
    real = folder_sync._snapshot

    def spy(root, metadata):
        paths.append(metadata["path"].replace("\\", "/").rsplit("/", 1)[1])
        return real(root, metadata)

    monkeypatch.setattr(folder_sync, "_snapshot", spy)
    return paths


def _periodic(folder: dict) -> dict:
    folder_sync._enqueue_periodic()
    with rag_db.get_connection() as conn:
        job_id = conn.execute(
            "SELECT id FROM linked_folder_sync_jobs WHERE folder_id=? AND status='pending'",
            (folder["id"],),
        ).fetchone()["id"]
    folder_sync.reconcile_folder(job_id)
    return folder_sync.get_job(job_id)


def _warnings(caplog) -> list[logging.LogRecord]:
    return [
        r
        for r in caplog.records
        if r.name == folder_sync.logger.name and r.levelno >= logging.WARNING
    ]


def test_oversized_files_are_reported_without_being_opened(linked, opened, caplog):
    source, folder = linked
    (source / "good.txt").write_text("words to index", encoding = "utf-8")
    for index in range(5):
        (source / f"big{index}.pdf").write_bytes(b"x" * (LIMIT + 1))

    with caplog.at_level(logging.WARNING):
        jobs = [_periodic(folder) for _ in range(4)]

    assert opened == ["good.txt"]
    records = _warnings(caplog)
    assert len(records) == 1 and records[0].exc_info is None
    assert "5 file(s)" in records[0].getMessage() and "and 2 more" in records[0].getMessage()
    for job in jobs:
        assert job["status"] == "failed" and job["failed"] == 5
        view = _folder_job_view(job)
        assert view["syncedFiles"] == view["discoveredFiles"] == 6
    view = _folder_view(folder_sync.get_folder(folder["id"]))
    assert view["failureCount"] == 5
    assert "size limit" in view["failures"][0]["error"]


def test_an_oversized_file_is_indexed_once_it_fits(linked, opened, monkeypatch):
    source, folder = linked
    big = source / "big.txt"
    big.write_text("word " * LIMIT, encoding = "utf-8")
    assert _periodic(folder)["failed"] == 1

    # The file is unchanged, so only the current limit can say it fits now.
    monkeypatch.setattr(config, "MAX_UPLOAD_BYTES", LIMIT * 100)
    job = _periodic(folder)
    assert job["status"] == "completed" and job["added"] == 1
    assert opened == ["big.txt"]


def test_an_indexed_file_that_outgrows_the_limit_keeps_its_index(linked, opened):
    source, folder = linked
    doc = source / "doc.txt"
    doc.write_text("small", encoding = "utf-8")
    assert _periodic(folder)["added"] == 1
    doc.write_text("word " * LIMIT, encoding = "utf-8")

    job = _periodic(folder)

    assert job["failed"] == 1 and job["deleted"] == 0
    assert opened == ["doc.txt"]
    with rag_db.get_connection() as conn:
        assert conn.execute("SELECT COUNT(*) FROM linked_folder_files").fetchone()[0] == 1


def test_only_oversized_files_left_do_not_wait_for_the_embedding_model(linked, monkeypatch):
    source, folder = linked
    (source / "big.pdf").write_bytes(b"x" * (LIMIT + 1))
    monkeypatch.setattr(embeddings, "download_required", lambda *_: True)

    assert _periodic(folder)["error"] == "1 file(s) could not be indexed (big.pdf)"


def test_a_locked_file_is_retried_every_pass_but_logged_once(linked, monkeypatch, caplog):
    """Closing the program that holds a file changes neither its size nor its mtime."""
    source, folder = linked
    (source / "open.docx.txt").write_text("words to index", encoding = "utf-8")
    real = folder_sync._snapshot
    attempts = []

    def locked(root, metadata):
        attempts.append(metadata["path"])
        raise PermissionError(13, "Permission denied", metadata["path"])

    monkeypatch.setattr(folder_sync, "_snapshot", locked)
    with caplog.at_level(logging.WARNING):
        for _ in range(3):
            assert _periodic(folder)["status"] == "failed"
    assert len(attempts) == 3
    records = _warnings(caplog)
    assert len(records) == 1 and records[0].exc_info

    # A failure that lasts is worth a line again once its entry has expired.
    caplog.clear()
    with monkeypatch.context() as clock, caplog.at_level(logging.WARNING):
        clock.setattr(folder_sync, "_FAILED_RETRY_S", 0)
        _periodic(folder)
    assert len(_warnings(caplog)) == 1

    monkeypatch.setattr(folder_sync, "_snapshot", real)
    job = _periodic(folder)
    assert job["status"] == "completed" and job["added"] == 1
    assert folder_sync.get_folder(folder["id"])["failed_files"] is None


def test_a_document_that_cannot_be_recorded_is_retried_but_logged_once(linked, monkeypatch, caplog):
    source, folder = linked
    (source / "good.txt").write_text("words to index", encoding = "utf-8")
    real = folder_sync._install_mapping

    def busy(*_args):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(folder_sync, "_install_mapping", busy)
    with caplog.at_level(logging.WARNING):
        for _ in range(3):
            assert _periodic(folder)["status"] == "failed"
    records = _warnings(caplog)
    assert len(records) == 1 and records[0].exc_info

    monkeypatch.setattr(folder_sync, "_install_mapping", real)
    assert _periodic(folder)["added"] == 1


def test_a_file_remembered_as_failed_leaves_no_work(linked, monkeypatch):
    """The composer holds a message while a pass has files left, so skipped ones must not count."""
    source, folder = linked
    (source / "blank.txt").write_text("   ", encoding = "utf-8")
    assert _periodic(folder)["failed"] == 1
    entry = json.loads(folder_sync.get_folder(folder["id"])["failed_files"])["blank.txt"]
    assert "recheck" not in entry

    left = []
    real = folder_sync._set_job

    def spy(job_id, **values):
        real(job_id, **values)
        view = _folder_job_view(folder_sync.get_job(job_id))
        left.append(view["discoveredFiles"] - view["syncedFiles"])

    monkeypatch.setattr(folder_sync, "_set_job", spy)
    assert _periodic(folder)["failed"] == 1
    assert left and not any(left)


def test_listing_folders_does_not_sort_the_failure_lists_per_file(linked, monkeypatch):
    """With 7,173 files and 280 failures each read copied 600 MB and took 1.8 s."""
    source, folder = linked
    for index in range(3):
        (source / f"note{index}.txt").write_text(f"words {index}", encoding = "utf-8")
    assert _periodic(folder)["added"] == 3
    empty = source.parent / "empty"
    empty.mkdir()
    folder_sync.create_folder(scope_type = "project", scope_id = "p1", path = str(empty), name = "Empty")

    queries: list[str] = []
    connect = rag_db.get_connection

    def traced():
        conn = connect()
        conn.set_trace_callback(queries.append)
        return conn

    monkeypatch.setattr(rag_db, "get_connection", traced)
    rows = folder_sync.list_folders(folder["scope"])
    monkeypatch.undo()

    assert [(row["name"], row["file_count"]) for row in rows] == [("Docs", 3), ("Empty", 0)]
    listing = next(query for query in queries if "file_count" in query)
    with rag_db.get_connection() as conn:
        plan = [row["detail"] for row in conn.execute(f"EXPLAIN QUERY PLAN {listing}")]
    assert not any("GROUP BY" in step for step in plan), plan


def test_a_job_says_whether_only_the_timer_wants_it(linked):
    _, folder = linked

    def active() -> dict:
        row = folder_sync.list_folders(folder["scope"])[0]
        return _folder_job_view(folder_sync.get_job(row["active_job_id"]))

    folder_sync._enqueue_periodic()
    timed = active()
    assert timed["background"] is True

    # A user's request joins the queued rescan, which is then theirs to wait for.
    assert folder_sync.request_sync(folder["id"]) == timed["id"]
    assert active()["background"] is False
    folder_sync._enqueue_periodic()
    assert active()["background"] is False
    folder_sync.reconcile_folder(timed["id"])

    # Joining a running rescan also queues a follow-up; both are the user's.
    folder_sync._enqueue_periodic()
    running = active()["id"]
    with rag_db.get_connection() as conn:
        conn.execute("UPDATE linked_folder_sync_jobs SET status='running' WHERE id=?", (running,))
        conn.commit()
    folder_sync.request_sync(folder["id"])
    assert active()["background"] is False
    folder_sync.reconcile_folder(running)
    assert active()["id"] != running and active()["background"] is False


def test_a_follow_up_folded_into_a_timed_rescan_is_still_the_users(linked):
    """Another process can queue its rescan between a job's end and its follow-up."""
    _, folder = linked
    finished = folder_sync.request_sync(folder["id"])
    with rag_db.get_connection() as conn:
        conn.execute(
            "UPDATE linked_folder_sync_jobs SET status='completed', successor_kind='sync' "
            "WHERE id=?",
            (finished,),
        )
        conn.commit()
    folder_sync._enqueue_periodic()
    timed = folder_sync.list_folders(folder["scope"])[0]["active_job_id"]
    assert _folder_job_view(folder_sync.get_job(timed))["background"] is True

    folder_sync._queue_successor(finished)

    assert folder_sync.list_folders(folder["scope"])[0]["active_job_id"] == timed
    assert _folder_job_view(folder_sync.get_job(timed))["background"] is False


def test_an_existing_job_table_gains_the_periodic_column():
    conn = sqlite3.connect(":memory:")
    conn.execute(
        "CREATE TABLE linked_folder_sync_jobs(id TEXT, successor_kind TEXT, up_to_date INTEGER, "
        "checked INTEGER)"
    )
    conn.execute("INSERT INTO linked_folder_sync_jobs(id) VALUES('old')")
    rag_db.ensure_linked_folder_columns(conn)
    rag_db.ensure_linked_folder_columns(conn)
    assert conn.execute("SELECT periodic FROM linked_folder_sync_jobs").fetchone()[0] == 0
