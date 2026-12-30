# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Removing an uploaded folder: one request does what one DELETE per file did."""

import random
import sqlite3
import threading

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auth.authentication import get_current_subject
from core.rag import ingestion, parsers, store
from routes import rag as rag_routes
from storage import rag_db
from test_rag_delete_document_scan import _add, _copy, _dump, _populate
from utils.account_context import AccountContext, bind_account, reset_account
from utils.paths import ensure_dir, rag_uploads_root

pytestmark = pytest.mark.skipif(
    not rag_db.RAG_AVAILABLE or not hasattr(sqlite3.Connection, "enable_load_extension"),
    reason = "sqlite-vec is not installed or this sqlite3 cannot load extensions",
)

DELETE_MANY = "/api/rag/documents/delete"


@pytest.fixture
def client(rag_home):
    app = FastAPI()
    app.include_router(rag_routes.router, prefix = "/api/rag")
    app.dependency_overrides[get_current_subject] = lambda: "tester"
    return TestClient(app)


def _stored_file(name):
    path = ensure_dir(rag_uploads_root()) / name
    path.write_text("words", encoding = "utf-8")
    return path


def _document(conn, name, path, **fields):
    return store.create_document(
        conn,
        scope = fields.pop("scope", "thread:t"),
        filename = f"folder/{name}",
        sha256 = name,
        document_id = name,
        status = "completed",
        stored_path = str(path),
        **fields,
    )


@pytest.mark.parametrize("seed", range(4))
def test_one_request_leaves_the_same_rows_as_one_request_per_file(client, rag_conn, seed):
    _populate(rag_conn, seed = seed)
    reference = _copy(rag_conn)
    rng = random.Random(seed)
    ids = [r[0] for r in rag_conn.execute("SELECT id FROM documents")]
    going = rng.sample(ids, rng.randint(2, len(ids)))
    try:
        for document_id in going:
            store.delete_document(reference, document_id)
        response = client.post(DELETE_MANY, json = {"ids": going + going[:2]})
        assert response.status_code == 200
        assert response.json() == {"failed": []}
        assert _dump(rag_conn) == _dump(reference)
    finally:
        reference.close()


def test_a_refused_file_gets_the_answer_of_the_single_route_and_the_others_go(
    client, rag_conn, tmp_path
):
    conn = rag_conn
    files = {name: _stored_file(f"{name}.txt") for name in ("a", "linked", "retired", "b")}
    outside = tmp_path / "users-own.txt"
    outside.write_text("words", encoding = "utf-8")
    files["outside"] = outside
    conn.execute(
        "INSERT INTO linked_folder_retired_scopes(scope, retired_at) "
        "VALUES('kb:retired', '2026-01-01T00:00:00')"
    )
    for name, path in files.items():
        _document(
            conn,
            name,
            path,
            scope = "kb:retired" if name == "retired" else "thread:t",
            linked_folder_id = "folder-1" if name == "linked" else None,
        )
    conn.commit()

    response = client.post(
        DELETE_MANY, json = {"ids": ["a", "gone", "linked", "retired", "outside", "b"]}
    )

    assert response.status_code == 200
    failed = response.json()["failed"]
    assert [entry["id"] for entry in failed] == ["gone", "linked", "retired"]
    for entry in failed:
        single = client.delete(f"/api/rag/documents/{entry['id']}")
        assert (entry["status"], entry["detail"]) == (single.status_code, single.json()["detail"])
    assert {r[0] for r in conn.execute("SELECT id FROM documents")} == {"linked", "retired"}
    # Only copies the app made are removed, never the user's own file.
    assert {name for name, path in files.items() if path.exists()} == {
        "linked",
        "retired",
        "outside",
    }


def test_a_large_folder_takes_one_scan_per_part(client, rag_conn, monkeypatch):
    rng = random.Random(0)
    ids = [f"doc{n}" for n in range(1100)]
    for document_id in ids:
        store.create_document(
            rag_conn,
            scope = "thread:t",
            filename = document_id,
            sha256 = document_id,
            document_id = document_id,
            status = "completed",
        )
    _add(rag_conn, rng, "thread:t", "kept", ["alpha bravo"])
    rag_conn.execute("UPDATE documents SET num_chunks = 10")
    rag_conn.commit()
    parts = []
    real = store.delete_documents

    def counted(conn, document_ids, **options):
        parts.append(len(document_ids))
        return real(conn, document_ids, **options)

    monkeypatch.setattr(store, "delete_documents", counted)
    # More ids than the oldest SQLite takes in one statement.
    assert client.post(DELETE_MANY, json = {"ids": ids}).json() == {"failed": []}
    # The write lock is given back after every 10,000 chunks.
    assert parts == [1000, 100]
    assert [r[0] for r in rag_conn.execute("SELECT id FROM documents")] == ["kept"]

    assert client.post(DELETE_MANY, json = {"ids": []}).json() == {"failed": []}


def test_a_folder_removed_while_it_is_indexed_stays_removed(
    client, rag_conn, stub_embeddings, monkeypatch
):
    started, release = threading.Event(), threading.Event()
    parse = parsers.parse

    def blocked_parse(path):
        started.set()
        assert release.wait(10)
        return parse(path)

    monkeypatch.setattr(parsers, "parse", blocked_parse)
    files = [_stored_file(f"running{n}.txt") for n in range(3)]
    jobs = [
        ingestion.start_ingestion("thread:t", None, "t", f"folder/{path.name}", str(path))
        for path in files
    ]
    try:
        assert started.wait(10)
        response = client.post(DELETE_MANY, json = {"ids": [document_id for document_id, _ in jobs]})
        assert response.json() == {"failed": []}
    finally:
        release.set()
        for _, job in jobs:
            list(ingestion.job_events(job))
    for table in ("documents", "chunks", "chunks_fts"):
        assert rag_conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0
    assert not any(path.exists() for path in files)


def test_an_account_cannot_remove_the_files_of_another(rag_home):
    upload = _stored_file("owner.txt")
    conn = rag_db.get_connection()
    try:
        _document(conn, "owners", upload)
    finally:
        conn.close()

    token = bind_account(AccountContext("a" * 32, "alice"))
    try:
        answer = rag_routes.delete_documents(
            rag_routes.DeleteDocumentsRequest(ids = ["owners"]), subject = "alice"
        )
    finally:
        reset_account(token)

    assert [entry["status"] for entry in answer["failed"]] == [404]
    assert upload.exists()
    conn = rag_db.get_connection()
    try:
        assert store.get_document(conn, "owners") is not None
    finally:
        conn.close()
