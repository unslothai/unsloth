# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Ingestion lifecycle tests: pending -> completed, SSE events, dedupe, delete."""

import os
import sqlite3
import threading
import time

import pytest

from core.rag import ingestion, store
from storage import rag_db


def _write(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text, encoding = "utf-8")
    return str(path)


def _drain(job_id):
    return list(ingestion.job_events(job_id))


def _wait_finished(
    job_id,
    timeout = 30.0,
    terminal = ("completed", "failed", "cancelled"),
):
    deadline = time.time() + timeout
    while time.time() < deadline:
        status = ingestion.get_job_status(job_id)
        if status and status["status"] in terminal:
            return status
        time.sleep(0.05)
    raise AssertionError("ingestion did not finish in time")


def _wait_completed(job_id, timeout = 30.0):
    return _wait_finished(job_id, timeout, ("completed", "failed"))


def test_initial_connection_failure_marks_ingestion_failed(rag_home, monkeypatch, tmp_path):
    path = _write(tmp_path, "doc.txt", "alpha bravo")
    scope = store.kb_scope("K1")
    conn = rag_db.get_connection()
    try:
        document_id = store.create_document(
            conn,
            scope = scope,
            filename = "doc.txt",
            sha256 = "hash",
            stored_path = path,
            status = "pending",
        )
        job_id = ingestion._new_job(conn, document_id, scope)
    finally:
        conn.close()
    original_get_connection = rag_db.get_connection
    attempts = 0

    def fail_once():
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise sqlite3.OperationalError("database is busy")
        return original_get_connection()

    monkeypatch.setattr(rag_db, "get_connection", fail_once)
    ingestion._run(job_id, document_id, scope, path, None)

    assert ingestion.get_job_status(job_id)["status"] == "failed"


def test_ingestion_lifecycle_pending_to_completed(rag_home, stub_embeddings, tmp_path):
    path = _write(tmp_path, "doc.txt", "alpha bravo charlie " * 50)
    scope = store.kb_scope("K1")
    doc_id, job_id = ingestion.start_ingestion(scope, "K1", None, "doc.txt", path)

    conn = rag_db.get_connection()
    try:
        assert store.get_document(conn, doc_id)["status"] in {"pending", "running", "completed"}
    finally:
        conn.close()

    events = _drain(job_id)
    assert any(e["type"] == "progress" for e in events)
    assert events[-1]["type"] == "complete"
    assert events[-1]["num_chunks"] > 0

    status = _wait_completed(job_id)
    assert status["status"] == "completed"
    assert status["progress"] == 1.0

    conn = rag_db.get_connection()
    try:
        doc = store.get_document(conn, doc_id)
        assert doc["status"] == "completed"
        assert doc["num_chunks"] > 0
        assert store.search_lexical(conn, scope, "alpha", 10)
    finally:
        conn.close()


def test_ingested_chunks_fit_the_embedding_model_input_limit(
    rag_home, stub_embeddings, tmp_path, monkeypatch
):
    from core.rag import embeddings

    monkeypatch.setattr(embeddings, "max_tokens", lambda model_name = None: 8)
    path = _write(tmp_path, "doc.txt", " ".join(f"word{i}" for i in range(60)))
    scope = store.kb_scope("K1")
    doc_id, job_id = ingestion.start_ingestion(scope, "K1", None, "doc.txt", path)
    assert _wait_completed(job_id)["status"] == "completed"

    conn = rag_db.get_connection()
    try:
        rows = conn.execute("SELECT text FROM chunks WHERE document_id=?", (doc_id,)).fetchall()
    finally:
        conn.close()
    assert len(rows) > 1
    assert max(len(row["text"].split()) for row in rows) <= 8


@pytest.mark.parametrize("model_limit", [3, 6, None])
def test_ingestion_repairs_chunks_over_the_model_limit(
    rag_home, stub_embeddings, tmp_path, monkeypatch, model_limit
):
    from core.rag import config, embeddings

    def count(text):
        return len(text.split()) + 2 * text.count("bb cc")

    real_encode = embeddings.encode

    def encode(texts, **kwargs):
        if model_limit is not None and any(count(text) > model_limit for text in texts):
            raise ValueError("Input exceeds the embedding model's token limit")
        return real_encode(texts, **kwargs)

    monkeypatch.setattr(config, "CHUNK_TOKENS", 3)
    monkeypatch.setattr(config, "CHUNK_OVERLAP", 1)
    monkeypatch.setattr(embeddings, "max_tokens", lambda model_name = None: model_limit)
    monkeypatch.setattr(embeddings, "token_counter", lambda model_name = None: count)
    monkeypatch.setattr(embeddings, "encode", encode)
    text = "aa bb cc dd"
    path = _write(tmp_path, "doc.txt", text)
    doc_id, job_id = ingestion.start_ingestion(
        store.kb_scope("K1"), "K1", None, "doc.txt", path, background = False
    )
    assert ingestion.get_job_status(job_id)["status"] == "completed"

    conn = rag_db.get_connection()
    try:
        rows = conn.execute(
            "SELECT text, token_count, page_char_start, page_char_end "
            "FROM chunks WHERE document_id=? ORDER BY chunk_index",
            (doc_id,),
        ).fetchall()
    finally:
        conn.close()
    assert rows
    if model_limit == 3:
        assert all(row["token_count"] <= model_limit for row in rows)
        assert all(
            row["text"] == text[row["page_char_start"] : row["page_char_end"]] for row in rows
        )
        covered = {i for row in rows for i in range(row["page_char_start"], row["page_char_end"])}
        assert all(i in covered for i, char in enumerate(text) if not char.isspace())
    else:
        assert [row["text"] for row in rows] == ["aa bb cc", "cc dd"]
        assert [row["token_count"] for row in rows] == [5, 2]


def test_ingestion_skips_chunk_write_when_the_document_was_deleted(
    rag_home, stub_embeddings, tmp_path, monkeypatch
):
    """A project delete mid-job must not leave chunks under a scope nothing can reach."""
    path = _write(tmp_path, "doc.txt", "alpha bravo charlie " * 50)
    scope = store.project_scope("P1")
    real_embed_all = ingestion._embed_all
    deleted = {}
    doc_id_known = threading.Event()

    def delete_document_then_embed(
        texts,
        model_name,
        on_progress = None,
    ):
        vectors = real_embed_all(texts, model_name, on_progress)
        doc_id_known.wait(30)
        conn = rag_db.get_connection()
        try:
            store.delete_document(conn, deleted["id"])
        finally:
            conn.close()
        return vectors

    monkeypatch.setattr(ingestion, "_embed_all", delete_document_then_embed)
    doc_id, job_id = ingestion.start_ingestion(scope, None, None, "doc.txt", path, project_id = "P1")
    deleted["id"] = doc_id
    doc_id_known.set()

    assert _wait_finished(job_id)["status"] == "cancelled"
    conn = rag_db.get_connection()
    try:
        assert store.get_document(conn, doc_id) is None
        assert store.search_lexical(conn, scope, "alpha", 10) == []
    finally:
        conn.close()


def test_ingestion_skips_an_empty_completion_when_the_document_was_deleted(
    rag_home, stub_embeddings, tmp_path, monkeypatch
):
    """An empty parse must not index a deleted document or retire the one it replaced."""
    path = _write(tmp_path, "empty.txt", "alpha bravo charlie " * 50)
    scope = store.project_scope("P1")
    deleted = {}
    doc_id_known = threading.Event()
    real_chunk_pages = ingestion.chunking.chunk_pages

    def delete_document_then_return_nothing(*args, **kwargs):
        real_chunk_pages(*args, **kwargs)
        doc_id_known.wait(30)
        conn = rag_db.get_connection()
        try:
            store.delete_document(conn, deleted["id"])
        finally:
            conn.close()
        return []

    monkeypatch.setattr(ingestion.chunking, "chunk_pages", delete_document_then_return_nothing)
    doc_id, job_id = ingestion.start_ingestion(
        scope, None, None, "empty.txt", path, project_id = "P1"
    )
    deleted["id"] = doc_id
    doc_id_known.set()

    assert _wait_finished(job_id)["status"] == "cancelled"
    conn = rag_db.get_connection()
    try:
        assert store.get_document(conn, doc_id) is None
    finally:
        conn.close()


def test_ingestion_dedupe_by_hash(rag_home, stub_embeddings, tmp_path):
    path = _write(tmp_path, "doc.txt", "alpha bravo charlie")
    scope = store.kb_scope("K1")
    doc_id, job_id = ingestion.start_ingestion(scope, "K1", None, "doc.txt", path)
    _drain(job_id)
    _wait_completed(job_id)

    path2 = _write(tmp_path, "copy.txt", "alpha bravo charlie")
    doc_id2, job_id2 = ingestion.start_ingestion(scope, "K1", None, "copy.txt", path2)
    events = _drain(job_id2)
    assert doc_id2 == doc_id
    assert any(e.get("deduped") for e in events)

    conn = rag_db.get_connection()
    try:
        assert len(store.list_documents(conn, scope)) == 1
    finally:
        conn.close()


def test_identical_files_in_folders_and_loose_stay_separate_documents(
    rag_home, stub_embeddings, tmp_path
):
    from unittest.mock import patch

    scope = store.kb_scope("K1")

    def upload(name):
        path = _write(tmp_path, "cast.txt", "alpha bravo charlie")
        doc_id, job_id = ingestion.start_ingestion(scope, "K1", None, name, path)
        _drain(job_id)
        _wait_completed(job_id)
        return doc_id

    one = upload("Book/one/cast.txt")
    with patch.object(store, "prefetch_donor_vectors", wraps = store.prefetch_donor_vectors) as read:
        two = upload("Book/two/cast.txt")
        assert upload("Book/one/cast.txt") == one
    loose = upload("cast.txt")
    assert upload("renamed.txt") == loose
    conn = rag_db.get_connection()
    try:
        docs = store.list_documents(conn, scope)
        hits = store.search_lexical(conn, scope, "bravo", 5, document_id = two)
    finally:
        conn.close()
    assert sorted(d["filename"] for d in docs) == [
        "Book/one/cast.txt",
        "Book/two/cast.txt",
        "cast.txt",
    ]
    assert hits
    read.assert_called_once()


def test_start_ingestion_accepts_precomputed_content_hash(
    rag_home, stub_embeddings, tmp_path, monkeypatch
):
    """Linked-folder sync passes a precomputed digest so the file is not fully read twice."""
    path = _write(tmp_path, "doc.txt", "alpha bravo charlie")
    scope = store.kb_scope("K1")
    precomputed = ingestion._sha256_file(path)

    calls = []
    original = ingestion._sha256_file

    def counting(p):
        calls.append(p)
        return original(p)

    monkeypatch.setattr(ingestion, "_sha256_file", counting)
    doc_id, job_id = ingestion.start_ingestion(
        scope, "K1", None, "doc.txt", path, content_hash = precomputed
    )
    _drain(job_id)
    _wait_completed(job_id)

    assert calls == []
    conn = rag_db.get_connection()
    try:
        assert store.get_document(conn, doc_id)["sha256"] == precomputed
    finally:
        conn.close()


@pytest.mark.parametrize("owner", ["knowledge_base", "thread", "project"])
def test_upload_routes_hand_ingestion_the_digest_from_the_copy(
    rag_home, stub_embeddings, monkeypatch, owner
):
    import hashlib
    import io

    from routes import rag as rag_routes
    from storage import studio_db

    # Over one 1 MiB read block, so a digest built from a single block would not match.
    payload = b"alpha bravo charlie delta\n" * 44_000

    class _Up:
        filename = "notes.txt"
        file = io.BytesIO(payload)

    rehashed = []
    original = ingestion._sha256_file

    def counting(path):
        rehashed.append(path)
        return original(path)

    opened = []
    builtin_open = open

    def recording_open(path, *args, **kwargs):
        opened.append((str(path), args[0] if args else kwargs.get("mode", "r")))
        return builtin_open(path, *args, **kwargs)

    monkeypatch.setattr(ingestion, "_sha256_file", counting)
    # A module global shadows the builtin, so only routes/rag.py's own opens are recorded.
    monkeypatch.setattr(rag_routes, "open", recording_open, raising = False)

    # Called directly, unpassed Form/File params keep truthy FastAPI sentinels; pass every one.
    call = dict(
        file = _Up(),
        native_path_lease = None,
        relative_path = "Book/one/notes.txt",
        ocr = None,
        caption = None,
        subject = "test",
    )
    if owner == "knowledge_base":
        conn = rag_db.get_connection()
        try:
            kb_id = store.create_kb(conn, name = "Digest")
        finally:
            conn.close()
        result = rag_routes.upload_kb_document(kb_id, **call)
    elif owner == "thread":
        result = rag_routes.upload_thread_document("T1", **call)
    else:
        monkeypatch.setattr(studio_db, "get_chat_project", lambda value: {"id": value})
        result = rag_routes.upload_project_document("P1", **call)

    assert result["filename"] == "Book/one/notes.txt"
    _drain(result["jobId"])
    _wait_completed(result["jobId"])

    conn = rag_db.get_connection()
    try:
        assert store.get_document(conn, result["documentId"])["sha256"] == (
            hashlib.sha256(payload).hexdigest()
        )
    finally:
        conn.close()
    assert rehashed == []
    assert [mode for path, mode in opened if path.endswith(".txt")] == ["wb"]


def test_start_ingestion_rejects_malformed_content_hash(rag_home, stub_embeddings, tmp_path):
    path = _write(tmp_path, "doc.txt", "alpha bravo charlie")
    scope = store.kb_scope("K1")
    with pytest.raises(ValueError):
        ingestion.start_ingestion(scope, "K1", None, "doc.txt", path, content_hash = "not-a-sha256")


def test_manual_upload_does_not_dedupe_to_linked_folder_document(
    rag_home, stub_embeddings, tmp_path
):
    path = _write(tmp_path, "manual.txt", "alpha bravo charlie")
    scope = store.kb_scope("K1")
    sha = ingestion._sha256_file(path)
    conn = rag_db.get_connection()
    try:
        linked_id = store.create_document(
            conn,
            scope = scope,
            filename = "linked.txt",
            sha256 = sha,
            kb_id = "K1",
            status = "completed",
            linked_folder_id = "folder-1",
            linked_relative_path = "linked.txt",
        )
        store.set_document_status(conn, linked_id, "completed", num_chunks = 1)
    finally:
        conn.close()

    manual_id, job_id = ingestion.start_ingestion(scope, "K1", None, "manual.txt", path)
    events = _drain(job_id)
    _wait_completed(job_id)

    assert manual_id != linked_id
    assert not any(event.get("deduped") for event in events)
    conn = rag_db.get_connection()
    try:
        assert store.get_document(conn, linked_id) is not None
        assert store.get_document(conn, manual_id)["linked_folder_id"] is None
    finally:
        conn.close()


def test_ingestion_reingests_when_existing_has_zero_chunks(rag_home, stub_embeddings, tmp_path):
    # An empty prior ingest (e.g. scanned PDF before a vision model) must re-ingest, not dedupe.
    path = _write(tmp_path, "doc.txt", "alpha bravo charlie " * 50)
    sha = ingestion._sha256_file(path)
    scope = store.kb_scope("K1")
    conn = rag_db.get_connection()
    try:
        empty_id = store.create_document(conn, scope = scope, filename = "old.txt", sha256 = sha)
        store.set_document_status(conn, empty_id, "completed", num_chunks = 0)
    finally:
        conn.close()

    doc_id, job_id = ingestion.start_ingestion(scope, "K1", None, "doc.txt", path)
    events = _drain(job_id)
    _wait_completed(job_id)

    assert not any(e.get("deduped") for e in events)
    assert doc_id != empty_id
    conn = rag_db.get_connection()
    try:
        docs = store.list_documents(conn, scope)
        assert len(docs) == 1
        assert docs[0]["num_chunks"] > 0
    finally:
        conn.close()


def test_ingestion_dedupe_removes_duplicate_upload(rag_home, stub_embeddings):
    from utils.paths import ensure_dir, rag_uploads_root

    uploads = ensure_dir(rag_uploads_root())
    first_path = uploads / "doc.txt"
    duplicate_path = uploads / "copy.txt"
    first_path.write_text("alpha bravo charlie", encoding = "utf-8")
    duplicate_path.write_text("alpha bravo charlie", encoding = "utf-8")
    scope = store.project_scope("P1")

    doc_id, job_id = ingestion.start_ingestion(
        scope,
        None,
        None,
        "doc.txt",
        str(first_path),
        project_id = "P1",
    )
    _drain(job_id)
    _wait_completed(job_id)

    doc_id2, job_id2 = ingestion.start_ingestion(
        scope,
        None,
        None,
        "copy.txt",
        str(duplicate_path),
        project_id = "P1",
    )
    events = _drain(job_id2)
    assert doc_id2 == doc_id
    assert any(e.get("deduped") for e in events)
    assert first_path.exists()
    assert not duplicate_path.exists()


def test_ingestion_retry_replaces_failed_hash(rag_home, stub_embeddings):
    from utils.paths import ensure_dir, rag_uploads_root

    uploads = ensure_dir(rag_uploads_root())
    old_path = uploads / "failed.txt"
    retry_path = uploads / "retry.txt"
    old_path.write_text("alpha bravo charlie", encoding = "utf-8")
    retry_path.write_text("alpha bravo charlie", encoding = "utf-8")
    scope = store.project_scope("P1")
    sha = ingestion._sha256_file(str(old_path))

    conn = rag_db.get_connection()
    try:
        failed_id = store.create_document(
            conn,
            scope = scope,
            filename = "failed.txt",
            sha256 = sha,
            project_id = "P1",
            status = "failed",
            stored_path = str(old_path),
        )
    finally:
        conn.close()

    doc_id, job_id = ingestion.start_ingestion(
        scope,
        None,
        None,
        "retry.txt",
        str(retry_path),
        project_id = "P1",
    )
    events = _drain(job_id)
    assert doc_id != failed_id
    assert not any(e.get("deduped") for e in events)
    assert not old_path.exists()
    assert retry_path.exists()

    status = _wait_completed(job_id)
    assert status["status"] == "completed"
    conn = rag_db.get_connection()
    try:
        assert store.get_document(conn, failed_id) is None
        assert store.get_document(conn, doc_id)["status"] == "completed"
    finally:
        conn.close()


def test_delete_document_route_removes_stored_upload(rag_home):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from auth.authentication import get_current_subject
    from routes.rag import router
    from utils.paths import ensure_dir, rag_uploads_root

    upload = ensure_dir(rag_uploads_root()) / "delete-me.txt"
    upload.write_text("alpha bravo", encoding = "utf-8")
    scope = store.project_scope("P1")

    conn = rag_db.get_connection()
    try:
        doc_id = store.create_document(
            conn,
            scope = scope,
            filename = "delete-me.txt",
            sha256 = "delete-route-sha",
            project_id = "P1",
            status = "completed",
            stored_path = str(upload),
        )
    finally:
        conn.close()

    app = FastAPI()
    app.include_router(router, prefix = "/api/rag")
    app.dependency_overrides[get_current_subject] = lambda: "tester"
    client = TestClient(app)

    res = client.delete(f"/api/rag/documents/{doc_id}")
    assert res.status_code == 200
    assert not upload.exists()

    conn = rag_db.get_connection()
    try:
        assert store.get_document(conn, doc_id) is None
    finally:
        conn.close()


def test_get_job_status_includes_num_chunks(rag_home, stub_embeddings, tmp_path):
    path = _write(tmp_path, "doc.txt", "alpha bravo charlie " * 50)
    scope = store.kb_scope("K1")
    _doc_id, job_id = ingestion.start_ingestion(scope, "K1", None, "doc.txt", path)
    _drain(job_id)
    _wait_completed(job_id)
    status = ingestion.get_job_status(job_id)
    assert status["status"] == "completed"
    assert status["num_chunks"] and status["num_chunks"] > 0


def test_save_upload_rejects_oversize_file(rag_home, monkeypatch):
    import io

    from fastapi import HTTPException

    from core.rag import config
    from routes import rag as rag_routes
    from utils.paths import rag_uploads_root

    monkeypatch.setattr(config, "MAX_UPLOAD_BYTES", 1024)

    class _Up:
        filename = "big.txt"
        file = io.BytesIO(b"x" * 4096)

    with pytest.raises(HTTPException) as ei:
        rag_routes._save_upload(_Up())
    assert ei.value.status_code == 413
    assert list(rag_uploads_root().glob("*.txt")) == []


def test_ingestion_delete_removes_all_rows(rag_home, stub_embeddings, tmp_path):
    path = _write(tmp_path, "doc.txt", "alpha bravo charlie delta")
    scope = store.kb_scope("K1")
    doc_id, job_id = ingestion.start_ingestion(scope, "K1", None, "doc.txt", path)
    _drain(job_id)
    _wait_completed(job_id)

    conn = rag_db.get_connection()
    try:
        store.delete_document(conn, doc_id)
        assert store.get_document(conn, doc_id) is None
        assert store.search_lexical(conn, scope, "alpha", 10) == []
        assert store.list_documents(conn, scope) == []
    finally:
        conn.close()


def test_ingestion_rejects_unsupported_ext(rag_home, stub_embeddings, tmp_path):
    path = _write(tmp_path, "doc.xyz", "alpha")
    with pytest.raises(ValueError):
        ingestion.start_ingestion(store.kb_scope("K1"), "K1", None, "doc.xyz", path)


def test_ingestion_empty_doc_reports_failure(rag_home, stub_embeddings, tmp_path):
    path = _write(tmp_path, "empty.txt", "   \n  ")
    scope = store.kb_scope("K1")
    doc_id, job_id = ingestion.start_ingestion(scope, "K1", None, "empty.txt", path)
    events = _drain(job_id)
    assert events[-1]["type"] == "error"
    assert "No extractable text" in events[-1]["error"]
    status = _wait_completed(job_id)
    assert status["status"] == "failed"


def test_ingestion_empty_doc_failure_write_keeps_the_held_lock(
    rag_home, stub_embeddings, monkeypatch, tmp_path
):
    # The no-text branch raises inside BEGIN IMMEDIATE so the failed write commits with the lease renewal.
    held = []
    real = store.set_document_status

    def record(conn, document_id, status, **kwargs):
        if status == "failed":
            held.append(conn.in_transaction)
        return real(conn, document_id, status, **kwargs)

    monkeypatch.setattr(store, "set_document_status", record)
    path = _write(tmp_path, "empty.txt", "   \n  ")
    scope = store.kb_scope("K1")
    _, job_id = ingestion.start_ingestion(scope, "K1", None, "empty.txt", path)
    _drain(job_id)
    assert _wait_completed(job_id)["status"] == "failed"
    assert held == [True]


def test_ingestion_add_chunks_failure_rolls_back_partial_chunks(
    rag_home, stub_embeddings, monkeypatch, tmp_path
):
    import numpy as np
    from core.rag.chunking import Chunk

    path = _write(tmp_path, "partial.txt", "alpha bravo charlie")
    scope = store.kb_scope("K_ROLLBACK")
    conn = rag_db.get_connection()
    try:
        doc_id = store.create_document(
            conn,
            scope = scope,
            filename = "partial.txt",
            sha256 = "a" * 64,
            kb_id = "K_ROLLBACK",
            stored_path = path,
        )
        job_id = "job-partial-rollback"
        conn.execute(
            "INSERT INTO ingestion_jobs (id, document_id, scope, status, stage, progress, created_at) "
            "VALUES (?, ?, ?, 'running', 'chunking', 0.5, 1)",
            (job_id, doc_id, scope),
        )
        conn.commit()

        chunks = [
            Chunk(
                text = "orphaned secret chunk from failed ingest",
                chunk_index = 0,
                token_count = 6,
                page_number = None,
                source_page_index = None,
                page_char_start = None,
                page_char_end = None,
            ),
            Chunk(
                text = "second chunk with mismatched vector dim",
                chunk_index = 1,
                token_count = 6,
                page_number = None,
                source_page_index = None,
                page_char_start = None,
                page_char_end = None,
            ),
        ]
        vectors = [np.zeros(4, dtype = np.float32), np.zeros(5, dtype = np.float32)]

        monkeypatch.setattr(ingestion, "_progress", lambda *a, **k: None)
        with pytest.raises(Exception):
            ingestion._finish_document(
                conn, job_id, scope, doc_id, path, chunks, vectors, None, None
            )

        # Even if _run marks the document failed on the same connection, no partial chunks commit.
        store.set_document_status(conn, doc_id, "failed", error = "vector dim mismatch")
    finally:
        conn.close()

    conn2 = rag_db.get_connection()
    try:
        doc = store.get_document(conn2, doc_id)
        assert doc["status"] == "failed"
        assert doc["num_chunks"] == 0
        assert (
            conn2.execute(
                "SELECT COUNT(*) FROM chunks WHERE document_id = ?", (doc_id,)
            ).fetchone()[0]
            == 0
        )
        assert store.search_lexical(conn2, scope, "orphaned secret", 5) == []
    finally:
        conn2.close()


@pytest.mark.skipif(
    os.environ.get("RAG_REAL_EMBEDDER") != "1",
    reason = "set RAG_REAL_EMBEDDER=1 to run the real sentence-transformers test",
)
def test_ingestion_with_real_embedder(rag_home, tmp_path):
    path = _write(tmp_path, "doc.txt", "The Kestrel-9 turbine is rated at 9.5 megawatts.")
    scope = store.kb_scope("K1")
    doc_id, job_id = ingestion.start_ingestion(scope, "K1", None, "doc.txt", path)
    _drain(job_id)
    status = _wait_completed(job_id, timeout = 120.0)
    assert status["status"] == "completed"

    from core.rag import retrieval

    conn = rag_db.get_connection()
    try:
        hits = retrieval.retrieve_hybrid(conn, scope, "how much power does the turbine make?", k = 5)
        assert hits and hits[0].chunk_id == f"{doc_id}:0"
    finally:
        conn.close()
