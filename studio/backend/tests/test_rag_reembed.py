# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import contextlib
import hashlib
import threading
from types import SimpleNamespace

import pytest

from core.rag import chunking, config, embeddings, folder_sync, ingestion, reembed, retrieval, store
from storage import rag_db

import sqlite3

# Every test here writes vectors. Same gate as the rag_conn fixture (the macos-15 runner's sqlite3
# cannot load extensions, so RAG is unavailable there and the product reports it).
pytestmark = pytest.mark.skipif(
    not rag_db.RAG_AVAILABLE or not hasattr(sqlite3.Connection, "enable_load_extension"),
    reason = "sqlite-vec cannot be loaded by this Python's sqlite3",
)

OLD, NEW, NEWER = "org/old-embedder", "org/new-embedder", "org/newer-embedder"
WIDTHS = {OLD: 8, NEW: 12, NEWER: 12}  # same width: NEWER's rewrite must remove NEW's rows


@pytest.fixture
def models(rag_home, stub_embeddings, monkeypatch):
    state = {"model": OLD, "encoded": [], "fail": lambda texts: False}

    def encode(texts, model_name, **_):
        if model_name != OLD and (failure := state["fail"](texts)):
            raise failure if isinstance(failure, Exception) else RuntimeError("embedder down")
        state["encoded"].append((model_name, list(texts)))
        digests = (hashlib.sha256(f"{model_name}{t}".encode()).digest() for t in texts)
        return [[b / 255.0 + 1e-3 for b in d[: WIDTHS[model_name]]] for d in digests]

    monkeypatch.setattr(embeddings, "encode", encode)
    monkeypatch.setattr(embeddings, "max_tokens", lambda model_name = None: None)
    monkeypatch.setattr(reembed, "_jobs", {})
    monkeypatch.setattr(reembed, "_checked", set(), raising = False)
    monkeypatch.setattr(reembed, "_RETIRE_JOIN_SECONDS", 0.2)
    current = lambda fresh = False: state["model"] if fresh else state.get("cached", state["model"])
    monkeypatch.setattr(config, "effective_embedding_model", current)
    return state


def _connect():
    return contextlib.closing(rag_db.get_connection())


def _ingest(tmp_path, scope, name, text):
    (tmp_path / name).write_text(text, encoding = "utf-8")
    return ingestion.start_ingestion(
        scope, None, None, name, str(tmp_path / name), model_name = OLD, background = False
    )[0]


def _row(document_id):
    sql = "SELECT id, text FROM chunks WHERE document_id=? ORDER BY chunk_index"
    with _connect() as c:
        chunks = [tuple(r) for r in c.execute(sql, (document_id,))]
        return store.get_document(c, document_id)["embedding_model"], chunks


def _run_job():
    reembed.start()
    reembed._jobs["reembed"].thread.join(timeout = 10)
    return reembed.status()


def test_stale_documents_regain_dense_search_under_the_same_ids(models, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CHUNK_TOKENS", 3)
    scope = store.project_scope("P1")
    first = _ingest(tmp_path, scope, "a.txt", "alpha bravo charlie")
    second = _ingest(tmp_path, scope, "b.txt", "kilo lima mike\n\ndelta echo foxtrot")
    turn = _ingest(tmp_path, store.conversation_archive_scope("T1"), "turn.txt", "golf hotel")
    chunks = [_row(d)[1] for d in (first, second)]
    with _connect() as c:  # as archive_turns writes it
        store.set_document_status(c, turn, "completed", num_chunks = 0)
    models["model"] = NEW
    assert reembed.stale_counts() == {"documents": 2, "archived": 1}
    assert ((job := _run_job())["status"], job["done"], job["failed"]) == ("completed", 3, 0)
    assert reembed.stale_counts() == {"documents": 0, "archived": 0}
    assert [_row(first), _row(second)] == [(embeddings.embedding_identity(NEW), c) for c in chunks]
    with _connect() as c:
        hits = retrieval.retrieve_dense(c, scope, "delta echo foxtrot", k = 5, model_name = NEW)
    assert hits[0].chunk_id == chunks[1][1][0]


def test_documents_the_same_model_wrote_through_another_backend_re_embed_on_search(
    models, tmp_path, monkeypatch
):
    scope = store.kb_scope("K10")
    monkeypatch.setattr(embeddings, "_identity_backend_is_llama", lambda name: True)
    doc = _ingest(tmp_path, scope, "a.txt", "alpha bravo")
    llama = _row(doc)[0]
    monkeypatch.setattr(embeddings, "_identity_backend_is_llama", lambda name: False)
    assert reembed.stale_counts() == {"documents": 1, "archived": 0}
    with _connect() as c:
        retrieval.retrieve_dense(c, scope, "alpha bravo", k = 1, model_name = OLD)
    assert reembed.status() is not None
    reembed._jobs["reembed"].thread.join(timeout = 10)
    assert reembed.status()["status"] == "completed"
    assert _row(doc)[0] == embeddings.embedding_identity(OLD) != llama
    with _connect() as c:
        hits = retrieval.retrieve_dense(c, scope, "alpha bravo", k = 1, model_name = OLD)
    assert hits[0].chunk_id == f"{doc}:0"


def test_a_model_switch_leaves_re_embedding_to_the_user(models, tmp_path):
    scope = store.kb_scope("K11")
    _ingest(tmp_path, scope, "a.txt", "alpha bravo")
    models["model"] = NEW
    with _connect() as c:
        assert retrieval.retrieve_dense(c, scope, "alpha bravo", k = 1, model_name = NEW) == []
    assert reembed.status() is None


def test_documents_left_from_a_model_switch_keep_re_embedding_with_the_user(
    models, tmp_path, monkeypatch
):
    other = "org/other-embedder"
    monkeypatch.setitem(WIDTHS, other, WIDTHS[OLD])
    scope = store.kb_scope("K12")
    monkeypatch.setattr(embeddings, "_identity_backend_is_llama", lambda name: True)
    _ingest(tmp_path, scope, "a.txt", "alpha bravo")
    monkeypatch.setattr(embeddings, "_identity_backend_is_llama", lambda name: False)
    (tmp_path / "b.txt").write_text("charlie delta", encoding = "utf-8")
    ingestion.start_ingestion(
        scope, None, None, "b.txt", str(tmp_path / "b.txt"), model_name = other, background = False
    )
    assert reembed.stale_counts() == {"documents": 2, "archived": 0}
    with _connect() as c:
        retrieval.retrieve_dense(c, scope, "alpha bravo", k = 1, model_name = OLD)
    assert reembed.status() is None


def test_a_runtime_fallback_to_llama_server_leaves_the_st_vectors_alone(
    models, tmp_path, monkeypatch
):
    scope = store.kb_scope("K13")
    monkeypatch.setattr(embeddings, "_identity_backend_is_llama", lambda name: False)
    doc = _ingest(tmp_path, scope, "a.txt", "alpha bravo")
    st = _row(doc)[0]
    monkeypatch.setattr(embeddings, "_identity_backend_is_llama", lambda name: True)
    with _connect() as c:
        retrieval.retrieve_dense(c, scope, "alpha bravo", k = 1, model_name = OLD)
    assert reembed.status() is None and _row(doc)[0] == st


def test_a_model_switch_stops_an_automatic_re_embed(models, tmp_path, monkeypatch):
    scope = store.kb_scope("K14")
    monkeypatch.setattr(embeddings, "_identity_backend_is_llama", lambda name: True)
    _ingest(tmp_path, scope, "a.txt", "alpha bravo")
    monkeypatch.setattr(embeddings, "_identity_backend_is_llama", lambda name: False)
    healthy = _ingest(tmp_path, scope, "b.txt", "charlie delta")
    encode = embeddings.encode

    def switch_while_a_encodes(texts, model_name, **kw):
        if texts == ["alpha bravo"]:
            models["model"] = NEW
        return encode(texts, model_name, **kw)

    monkeypatch.setattr(embeddings, "encode", switch_while_a_encodes)
    with _connect() as c:
        retrieval.retrieve_dense(c, scope, "alpha", k = 1, model_name = OLD)
    reembed._jobs["reembed"].thread.join(timeout = 10)
    assert reembed.status()["status"] == "cancelled"
    assert _row(healthy)[0] == embeddings.embedding_identity(OLD)
    assert all(m != NEW for m, _ in models["encoded"])


def test_a_fallback_during_an_automatic_re_embed_stops_it(models, tmp_path, monkeypatch):
    scope = store.kb_scope("K15")
    llama = {"on": True}
    monkeypatch.setattr(embeddings, "_identity_backend_is_llama", lambda name: llama["on"])
    _ingest(tmp_path, scope, "a.txt", "alpha bravo")
    llama["on"] = False
    healthy = _ingest(tmp_path, scope, "b.txt", "charlie delta")
    st = _row(healthy)[0]
    encode = embeddings.encode

    def fall_back_while_a_encodes(texts, model_name, **kw):
        if texts == ["alpha bravo"]:
            llama["on"] = True
        return encode(texts, model_name, **kw)

    monkeypatch.setattr(embeddings, "encode", fall_back_while_a_encodes)
    with _connect() as c:
        retrieval.retrieve_dense(c, scope, "alpha", k = 1, model_name = OLD)
    reembed._jobs["reembed"].thread.join(timeout = 10)
    assert reembed.status()["status"] == "cancelled"
    assert _row(healthy)[0] == st


def test_a_re_embed_click_during_an_automatic_job_follows_a_model_switch(
    models, tmp_path, monkeypatch
):
    scope = store.kb_scope("K16")
    monkeypatch.setattr(embeddings, "_identity_backend_is_llama", lambda name: True)
    doc = _ingest(tmp_path, scope, "a.txt", "alpha bravo")
    monkeypatch.setattr(embeddings, "_identity_backend_is_llama", lambda name: False)
    encode = embeddings.encode

    def switch_and_click_while_a_encodes(texts, model_name, **kw):
        if texts == ["alpha bravo"] and model_name == OLD:
            models["model"] = NEW
            reembed.start()
        return encode(texts, model_name, **kw)

    monkeypatch.setattr(embeddings, "encode", switch_and_click_while_a_encodes)
    with _connect() as c:
        retrieval.retrieve_dense(c, scope, "alpha", k = 1, model_name = OLD)
    reembed._jobs["reembed"].thread.join(timeout = 10)
    assert reembed.status()["status"] == "completed"
    assert _row(doc)[0] == embeddings.embedding_identity(NEW)


def test_an_automatic_job_leaves_a_document_another_model_finished_meanwhile(
    models, tmp_path, monkeypatch
):
    other = "org/other-embedder"
    monkeypatch.setitem(WIDTHS, other, WIDTHS[OLD])
    scope = store.kb_scope("K17")
    monkeypatch.setattr(embeddings, "_identity_backend_is_llama", lambda name: True)
    _ingest(tmp_path, scope, "a.txt", "alpha bravo")
    monkeypatch.setattr(embeddings, "_identity_backend_is_llama", lambda name: False)
    (tmp_path / "b.txt").write_text("charlie delta", encoding = "utf-8")
    encode = embeddings.encode
    late = []

    def finish_an_upload_while_a_encodes(texts, model_name, **kw):
        if texts == ["alpha bravo"] and not late:
            late.append(
                ingestion.start_ingestion(
                    scope, None, None, "b.txt", str(tmp_path / "b.txt"),
                    model_name = other, background = False,
                )[0]
            )  # fmt: skip
        return encode(texts, model_name, **kw)

    monkeypatch.setattr(embeddings, "encode", finish_an_upload_while_a_encodes)
    with _connect() as c:
        retrieval.retrieve_dense(c, scope, "alpha", k = 1, model_name = OLD)
    reembed._jobs["reembed"].thread.join(timeout = 10)
    assert reembed.status()["status"] == "cancelled"
    assert _row(late[0])[0] == embeddings.embedding_identity(other)


def test_an_automatic_job_checks_every_new_document_before_embedding_any(
    models, tmp_path, monkeypatch
):
    monkeypatch.setattr(reembed, "_RESCAN_SECONDS", 0.0)
    other = "org/other-embedder"
    monkeypatch.setitem(WIDTHS, other, WIDTHS[OLD])
    scope = store.kb_scope("K17b")
    monkeypatch.setattr(embeddings, "_identity_backend_is_llama", lambda name: True)
    waiting = _ingest(tmp_path, scope, "a.txt", "alpha bravo")
    _ingest(tmp_path, scope, "b.txt", "charlie delta")
    monkeypatch.setattr(embeddings, "_identity_backend_is_llama", lambda name: False)
    encode = embeddings.encode
    late = {}

    def add_mixed_batch_while_b_encodes(texts, model_name, **kw):
        if texts == ["charlie delta"] and not late:
            (tmp_path / "bad.txt").write_text("different model", encoding = "utf-8")
            late["bad"] = ingestion.start_ingestion(
                scope,
                None,
                None,
                "bad.txt",
                str(tmp_path / "bad.txt"),
                model_name = other,
                background = False,
            )[0]
            monkeypatch.setattr(embeddings, "_identity_backend_is_llama", lambda name: True)
            late["good"] = _ingest(tmp_path, scope, "good.txt", "same model")
            monkeypatch.setattr(embeddings, "_identity_backend_is_llama", lambda name: False)
        return encode(texts, model_name, **kw)

    monkeypatch.setattr(embeddings, "encode", add_mixed_batch_while_b_encodes)
    with _connect() as c:
        retrieval.retrieve_dense(c, scope, "charlie", k = 1, model_name = OLD)
    reembed._jobs["reembed"].thread.join(timeout = 10)

    assert (reembed.status()["status"], reembed.status()["done"]) == ("cancelled", 1)
    assert _row(waiting)[0].startswith("llama-server:")
    assert _row(late["good"])[0].startswith("llama-server:")
    assert _row(late["bad"])[0] == embeddings.embedding_identity(other)
    assert sum(texts == ["same model"] for model, texts in models["encoded"] if model == OLD) == 1


@pytest.mark.parametrize(
    "starts_before_snapshot, first_encode_seconds, rewrites",
    [(True, 1.25, 1), (True, 0.75, 2), (False, 1.25, 2)],
    ids = ["pending_at_snapshot", "refresh_not_due", "pending_at_refresh"],
)
def test_automatic_refresh_rechecks_uploads_that_finish_at_an_existing_rowid(
    models, tmp_path, monkeypatch, starts_before_snapshot, first_encode_seconds, rewrites
):
    other = "org/other-embedder"
    monkeypatch.setitem(WIDTHS, other, WIDTHS[OLD])
    scope = store.kb_scope("K17c")
    monkeypatch.setattr(embeddings, "_identity_backend_is_llama", lambda name: True)
    originals = [_ingest(tmp_path, scope, f"{n}.txt", f"queued {n}") for n in range(4)]
    monkeypatch.setattr(embeddings, "_identity_backend_is_llama", lambda name: False)
    clock = SimpleNamespace(now = 0.0, monotonic = lambda: clock.now)
    monkeypatch.setattr(reembed, "time", clock)
    parse = ingestion.parsers.parse
    entered, release = threading.Event(), threading.Event()
    upload = tmp_path / "late.txt"
    upload.write_text("different model", encoding = "utf-8")

    def pause_upload(path):
        entered.set()
        assert release.wait(5)
        return parse(path)

    monkeypatch.setattr(ingestion.parsers, "parse", pause_upload)
    late = None

    def start_upload():
        document_id, job_id = ingestion.start_ingestion(
            scope, None, None, upload.name, str(upload), model_name = other, background = True
        )
        assert entered.wait(5)
        with _connect() as c:
            row = c.execute(
                "SELECT rowid, status FROM documents WHERE id=?", (document_id,)
            ).fetchone()
            assert row["status"] == "pending"
        return document_id, job_id, row["rowid"]

    if starts_before_snapshot:
        late = start_upload()
    encode = embeddings.encode

    def finish_upload_during_encode(texts, model_name, **kw):
        nonlocal late
        if model_name == OLD and texts == ["queued 3"]:
            if late is None:
                late = start_upload()
            clock.now = first_encode_seconds
        finish_text = "queued 3" if starts_before_snapshot else "queued 2"
        if model_name == OLD and texts == [finish_text]:
            document_id, job_id, original_rowid = late
            worker = ingestion._workers[job_id]
            release.set()
            worker.join(timeout = 5)
            with _connect() as c:
                row = c.execute(
                    "SELECT rowid, status FROM documents WHERE id=?", (document_id,)
                ).fetchone()
                assert (row["rowid"], row["status"]) == (original_rowid, "completed")
        if model_name == OLD and texts == ["queued 2"]:
            clock.now = 2.5
        return encode(texts, model_name, **kw)

    monkeypatch.setattr(embeddings, "encode", finish_upload_during_encode)
    calls = _count_scans(monkeypatch)
    try:
        reembed.start(embeddings.embedding_identity(OLD))
        reembed._jobs["reembed"].thread.join(timeout = 10)
    finally:
        release.set()

    state = reembed.status()
    assert (state["status"], state["done"], state["failed"]) == ("cancelled", rewrites, 0)
    assert sum(_row(doc)[0] == embeddings.embedding_identity(OLD) for doc in originals) == rewrites
    assert _row(late[0])[0] == embeddings.embedding_identity(other)
    assert calls["scan"] == 2  # startup count and initial snapshot only


def test_automatic_refresh_checks_a_completed_file_when_its_mapping_is_installed(
    models, tmp_path, monkeypatch
):
    monkeypatch.setattr(reembed, "_RESCAN_SECONDS", 0.0)
    monkeypatch.setitem(WIDTHS, NEW, WIDTHS[OLD])
    scope = store.kb_scope("K17d")
    monkeypatch.setattr(embeddings, "_identity_backend_is_llama", lambda name: True)
    waiting = _ingest(tmp_path, scope, "a.txt", "waiting")
    _ingest(tmp_path, scope, "b.txt", "first")
    monkeypatch.setattr(embeddings, "_identity_backend_is_llama", lambda name: False)
    path = tmp_path / "file.txt"
    path.write_text("another model", encoding = "utf-8")
    linked, _ = ingestion.start_ingestion(
        scope,
        None,
        None,
        path.name,
        str(path),
        model_name = NEW,
        background = False,
        linked_folder_id = "folder",
        linked_relative_path = path.name,
    )
    assert reembed.stale_counts()["documents"] == 2
    encode = embeddings.encode

    def install_during_encode(texts, model_name, **kw):
        if texts == ["first"]:
            metadata = dict(size_bytes = 13, mtime_ns = 1, device = 1, inode = 1)
            folder_sync._install_mapping({"id": "folder"}, path.name, metadata, linked, "hash")
        return encode(texts, model_name, **kw)

    monkeypatch.setattr(embeddings, "encode", install_during_encode)
    calls = _count_scans(monkeypatch)
    reembed.start(embeddings.embedding_identity(OLD))
    reembed._jobs["reembed"].thread.join(timeout = 10)
    assert (reembed.status()["status"], reembed.status()["done"]) == ("cancelled", 1)
    assert _row(waiting)[0].startswith("llama-server:")
    assert _row(linked)[0] == embeddings.embedding_identity(NEW)
    assert calls["scan"] == 2


def test_refresh_keeps_newer_uploads_ahead_of_an_older_one_that_finishes_late(
    models, tmp_path, monkeypatch
):
    monkeypatch.setattr(reembed, "_RESCAN_SECONDS", 0.0)
    monkeypatch.setitem(WIDTHS, OLD, WIDTHS[NEW])
    scope = store.kb_scope("K17e")
    # Same creation time forces the rowid tie-breaker when merging the late completion.
    monkeypatch.setattr(store, "_now", lambda: "2026-01-01T00:00:00+00:00")
    older = _ingest(tmp_path, scope, "a.txt", "older")
    _ingest(tmp_path, scope, "b.txt", "newer")
    _ingest(tmp_path, scope, "c.txt", "first")
    with _connect() as conn:
        store.set_document_status(conn, older, "pending")

    def finish_during_encode(texts):
        if texts == ["first"]:
            with _connect() as conn:
                store.set_document_status(conn, older, "completed")
        return False

    models.update(model = NEW, fail = finish_during_encode)
    calls = _count_scans(monkeypatch)
    assert _run_job()["done"] == 3
    assert [t for m, [t] in models["encoded"] if m == NEW] == ["first", "newer", "older"]
    assert calls["scan"] == 3


def test_failures_keep_the_old_index_and_only_a_streak_ends_the_job(models, tmp_path, monkeypatch):
    monkeypatch.setattr(reembed, "_MAX_CONSECUTIVE_FAILURES", 2)
    scope = store.kb_scope("K1")
    broken = _ingest(tmp_path, scope, "broken.txt", "poison alpha")
    healthy = _ingest(tmp_path, scope, "ok.txt", "bravo charlie")
    _ingest(tmp_path, scope, "broken2.txt", "poison bravo")
    original = (rag_db.VECTORS_DROPPED + embeddings.embedding_identity(OLD), _row(broken)[1])
    models.update(model = NEW, fail = lambda texts: any("poison" in t for t in texts))
    assert ((job := _run_job())["status"], job["done"], job["failed"]) == ("completed", 1, 2)
    assert (_row(broken), _row(healthy)[0]) == (original, embeddings.embedding_identity(NEW))
    models["fail"] = lambda texts: True
    job = _run_job()
    assert (job["status"], job["remaining"], job["error"]) == ("failed", 0, "embedder down")
    models["fail"] = lambda texts: embeddings.EmbeddingModelDownloadRequiredError("gone")
    assert ((job := _run_job())["status"], job["failed"], job["error"]) == ("failed", 0, "gone")


def test_a_model_switch_mid_job_redoes_what_the_previous_model_wrote(models, tmp_path):
    scope = store.kb_scope("K3")
    ids = [_ingest(tmp_path, scope, f"{n}.txt", f"text {n}") for n in "ab"]
    switch_while_a_encodes = lambda texts: texts == ["text a"] and models.update(model = NEWER)
    models.update(model = NEW, fail = switch_while_a_encodes)
    assert _run_job()["status"] == "completed"
    assert {_row(d)[0] for d in ids} == {embeddings.embedding_identity(NEWER)}
    with _connect() as c:
        assert c.execute("SELECT COUNT(*) FROM chunks_vec").fetchone()[0] == 2
        hit = retrieval.retrieve_dense(c, scope, "text b", k = 1, model_name = NEWER)[0]
    assert (hit.chunk_id, round(hit.score, 4)) == (f"{ids[1]}:0", 1.0)


def test_vectors_superseded_mid_encode_are_not_written_over_the_new_index(models, tmp_path):
    scope = store.kb_scope("K8")
    [_ingest(tmp_path, scope, f"{n}.txt", f"text {n}") for n in "ab"]
    switch_in_another_process = lambda texts: "cached" not in models and (
        _ingest(tmp_path, scope, "c.txt", "text c") and models.update(model = OLD, cached = NEW)
    )
    models.update(model = NEW, fail = switch_in_another_process)
    assert ((job := _run_job())["status"], job["done"]) == ("completed", 0)
    with _connect() as c:
        assert c.execute("SELECT COUNT(*) FROM chunks_vec").fetchone()[0] == 3


def test_an_upload_pinned_before_a_switch_leaves_the_new_index_alone(models, tmp_path):
    kb, thread = store.kb_scope("K13"), store.thread_scope("T13")
    _ingest(tmp_path, kb, "a.txt", "alpha bravo")
    models["model"] = NEW
    (tmp_path / "b.txt").write_text("kilo lima mike", encoding = "utf-8")
    fresh = ingestion.start_ingestion(
        kb, None, None, "b.txt", str(tmp_path / "b.txt"), background = False
    )[0]
    late = _ingest(tmp_path, thread, "c.txt", "golf hotel")  # pinned to OLD before the switch

    def top_hit(scope, query):
        with _connect() as c:
            return retrieval.retrieve_dense(c, scope, query, k = 5, model_name = NEW)[0].chunk_id

    with _connect() as c:
        # The selected model's write resized the table; the late write did not.
        assert rag_db.vec_table_dim(c) == WIDTHS[NEW]
        assert store.get_document(c, late)["status"] == "completed"
        assert [cid for cid, _ in store.search_lexical(c, thread, "golf", 5)] == [f"{late}:0"]
    assert top_hit(kb, "kilo lima mike") == f"{fresh}:0"
    assert _row(late)[0] == rag_db.VECTORS_DROPPED + embeddings.embedding_identity(OLD)
    assert reembed.stale_counts() == {"documents": 2, "archived": 0}
    assert _run_job()["done"] == 2
    assert top_hit(thread, "golf hotel") == f"{late}:0"


def test_web_ranking_pinned_before_a_switch_keeps_the_new_index(models, tmp_path):
    from core.rag import web_rank

    kb = store.kb_scope("K14")
    _ingest(tmp_path, kb, "a.txt", "alpha bravo")
    models["model"] = NEW
    (tmp_path / "b.txt").write_text("kilo lima mike", encoding = "utf-8")
    fresh = ingestion.start_ingestion(
        kb, None, None, "b.txt", str(tmp_path / "b.txt"), background = False
    )[0]
    text, _ = web_rank.retrieve_web_chunks(
        [{"title": "page", "text": "golf hotel india"}],
        "golf",
        top_n = 3,
        min_score = 0.0,
        model_name = OLD,
    )
    assert "golf hotel india" in text  # keyword ranking still answers
    with _connect() as c:
        assert rag_db.vec_table_dim(c) == WIDTHS[NEW]
        hits = retrieval.retrieve_dense(c, kb, "kilo lima mike", k = 5, model_name = NEW)
    assert hits[0].chunk_id == f"{fresh}:0"


def _resize_attempt(old_model, identity = None):
    """The selected model writes first; then ``old_model`` writes at another width. Returns the table
    width and whether the second document was left for Re-embed."""
    with _connect() as c:
        for doc, model, width in (("d1", NEW, WIDTHS[NEW]), ("d2", old_model, WIDTHS[OLD])):
            store.create_document(
                c,
                scope = "kb_x",
                filename = doc,
                sha256 = doc,
                document_id = doc,
                embedding_model = identity if doc == "d2" else None,
            )
            chunk = chunking.Chunk(f"text {doc}", 2, None, 0, 0, 0, 6)
            store.add_chunks(c, "kb_x", doc, [chunk], [[0.5] * width], model_name = model)
        dropped = (store.get_document(c, "d2")["embedding_model"] or "").startswith(
            rag_db.VECTORS_DROPPED
        )
        return rag_db.vec_table_dim(c), dropped


def test_an_unreadable_setting_never_resizes_the_table(models, monkeypatch):
    def stale_cache(fresh = False):  # the cache still holds the model from before the switch
        if fresh:
            raise OSError("settings store locked")
        return OLD

    monkeypatch.setattr(config, "effective_embedding_model", stale_cache)
    assert _resize_attempt(OLD) == (WIDTHS[NEW], True)


def test_a_connection_moved_to_another_server_never_resizes_the_table(models, monkeypatch):
    from core.rag import embed_connection

    models["model"] = NEW
    monkeypatch.setattr(config, "is_connection_model", lambda name: name == NEW)
    monkeypatch.setattr(
        embed_connection, "connection_identity", lambda name: "connection:new-server"
    )
    # The same saved name, encoded against the server it pointed at before the edit.
    assert _resize_attempt(NEW, identity = "connection:old-server") == (WIDTHS[NEW], True)


def test_a_resize_cannot_slip_between_the_width_check_and_the_write(models, monkeypatch):
    # The selected model switched to NEW after web ranking pinned OLD, whose width the table still has.
    with _connect() as c:
        rag_db.ensure_vec(c, WIDTHS[OLD])
        c.commit()
    models["model"] = NEW
    checked, resized = threading.Event(), threading.Event()
    real = rag_db.vec_table_dim

    def pause_after_the_check(conn):
        width = real(conn)
        if threading.current_thread() is threading.main_thread() and not checked.is_set():
            checked.set()
            resized.wait(2)  # gives the selected model's writer its chance to resize here
        return width

    def selected_writer():
        assert checked.wait(5)
        with _connect() as c:
            store.create_document(c, scope = "kb_n", filename = "n", sha256 = "n", document_id = "n")
            chunk = chunking.Chunk("text n", 2, None, 0, 0, 0, 6)
            store.add_chunks(c, "kb_n", "n", [chunk], [[0.5] * WIDTHS[NEW]], model_name = NEW)
        resized.set()

    monkeypatch.setattr(rag_db, "vec_table_dim", pause_after_the_check)
    writer = threading.Thread(target = selected_writer)
    writer.start()
    with _connect() as c:
        store.create_document(c, scope = "kb_o", filename = "o", sha256 = "o", document_id = "o")
        assert not c.in_transaction  # as web ranking calls it
        chunk = chunking.Chunk("text o", 2, None, 0, 0, 0, 6)
        store.add_chunks(c, "kb_o", "o", [chunk], [[0.5] * WIDTHS[OLD]], model_name = OLD)
    writer.join(10)
    monkeypatch.setattr(rag_db, "vec_table_dim", real)
    with _connect() as c:
        assert rag_db.vec_table_dim(c) == WIDTHS[NEW]
        assert store.get_document(c, "n")["embedding_model"] is None
        assert c.execute("SELECT chunk_id FROM chunks_vec").fetchall()[0][0] == "n:0"


def test_documents_a_width_change_stripped_stay_stale_after_switching_back(models, tmp_path):
    ids = [_ingest(tmp_path, store.kb_scope("K9"), f"{n}.txt", f"text {n}") for n in "ab"]
    models.update(model = NEW, fail = lambda t: t == ["text a"] and reembed.cancel() and False)
    assert _run_job()["status"] == "cancelled"  # b re-embedded, which dropped a's vectors
    models["model"] = OLD
    assert (reembed.stale_counts()["documents"], _run_job()["done"]) == (2, 2)
    old, chunk = embeddings.embedding_identity(OLD), chunking.Chunk("text b", 2, None, 0, 0, 0, 6)
    with _connect() as c:
        store.set_document_status(c, ids[1], "pending")  # still being ingested
        rag_db.ensure_vec(c, 4, ids[0]) or rag_db.ensure_vec(c, 6, ids[0])  # ids[0] is writing
        assert store.get_document(c, ids[1])["embedding_model"] == rag_db.VECTORS_DROPPED + old
        assert store.count_untagged_documents(c) == 0
        store.add_chunks(c, store.kb_scope("K9"), ids[1], [chunk], [[0.5] * 6])  # its writer lands
    assert [_row(d)[0] for d in ids] == [old, old]


def test_cancel_and_retirement_stop_before_the_document_in_flight_is_written(models, tmp_path):
    reembed.retire_account_reembed()  # no job yet
    document_id = _ingest(tmp_path, store.kb_scope("K6"), "a.txt", "alpha bravo")
    original = _row(document_id)
    models.update(model = NEW, fail = lambda texts: reembed.cancel() and False)
    assert (_run_job()["status"], _row(document_id)) == ("cancelled", original)
    entered, release = threading.Event(), threading.Event()
    models["fail"] = lambda texts: entered.set() or not release.wait(5)
    assert reembed.start()["remaining"] == 1 and entered.wait(5)
    with pytest.raises(RuntimeError, match = "not stopped"):
        reembed.retire_account_reembed()
    job = reembed._jobs["reembed"]  # still registered, so the retry below waits for it
    release.set()
    reembed.retire_account_reembed()
    assert (job.thread.is_alive(), job.status, reembed.status()) == (False, "cancelled", None)
    assert _row(document_id) == original


def test_chunks_past_the_limit_embed_a_prefix(models, tmp_path, monkeypatch):
    for i, text in enumerate(("six seven eight", "ten eleven twelve", "one two three four five")):
        _ingest(tmp_path, store.kb_scope("K4"), f"{i}.txt", text)
    limits = iter([3, 3, 2])  # read per document, newest first
    monkeypatch.setattr(embeddings, "max_tokens", lambda model_name = None: next(limits))
    models["model"] = NEW
    assert _run_job()["clipped_chunks"] == 2
    sent = [t for m, t in models["encoded"] if m == NEW]
    assert sent == [["one two three "], ["ten eleven twelve"], ["six seven "]]


def test_a_document_changed_while_it_encodes_is_not_overwritten_but_redone(models, tmp_path):
    [_ingest(tmp_path, store.kb_scope("K5"), f"{n}.txt", f"text {n}") for n in "ab"]
    widen = lambda: rag_db.ensure_vec(c := rag_db.get_connection(), 12) or c.commit() or c.close()
    models.update(model = NEW, widen = widen, fail = lambda t: models.pop("widen", bool)())
    assert ((job := _run_job())["status"], job["done"]) == ("completed", 2)
    sent = [t for m, [t] in models["encoded"] if m == NEW]
    assert sent == ["text b", "text b", "text a"]  # widened while b encoded: b re-read


def test_retirement_racing_a_start_waits_for_its_worker(models, tmp_path, monkeypatch):
    _ingest(tmp_path, store.kb_scope("K7"), "a.txt", "alpha bravo")
    models["model"] = NEW
    errors, racers = [], []

    def retire():
        try:
            reembed.retire_account_reembed()
        except Exception as exc:
            errors.append(exc)

    class Racing(threading.Thread):
        def start(self):
            racers.append(racer := threading.Thread(target = retire))
            racer.start()
            racer.join(0.3)  # retirement lands between publishing the job and starting its worker
            super().start()

    monkeypatch.setattr(reembed, "account_thread", lambda **kw: Racing(**kw))
    reembed.start()
    racers[0].join(5)
    assert errors == [] and reembed.status() is None


def test_a_swap_committed_mid_search_cannot_pass_an_old_space_score(models, tmp_path, monkeypatch):
    scope = store.kb_scope("K9")
    doc = _ingest(tmp_path, scope, "a.txt", "text a")
    models["model"] = NEW
    assert _run_job()["status"] == "completed"
    models["model"] = NEWER  # same width: NEW's vectors stay in the table until swapped
    original = store._drop_incompatible

    def swap_between_reads(conn, *args):
        # The swap's commit, from another connection, after the KNN read scored NEW's vector.
        with _connect() as other:
            other.execute(
                "UPDATE documents SET embedding_model=? WHERE id=?",
                (embeddings.embedding_identity(NEWER), doc),
            )
            other.commit()
        return original(conn, *args)

    monkeypatch.setattr(store, "_drop_incompatible", swap_between_reads)
    with _connect() as c:
        hits = retrieval.retrieve_dense(c, scope, "text a", k = 5, model_name = NEWER)
    assert hits == []


def test_a_many_chunk_document_clips_its_chunks_in_batched_counts(models, tmp_path, monkeypatch):
    words = [f"w{i}" for i in range(1700)]
    document_id = _ingest(tmp_path, store.kb_scope("K9"), "long.txt", " ".join(words))
    _, chunks = _row(document_id)
    assert len(chunks) > 2
    calls = {"many": [], "single": 0}

    def _counter(model_name = None):
        def _count(text):
            calls["single"] += 1
            return len(text.split())

        def _many(texts):
            calls["many"].append(len(texts))
            return [len(t.split()) for t in texts]

        _count.many = _many
        return _count

    sizes = sorted(len(text.split()) for _, text in chunks)
    limit = sizes[0]
    assert sizes[0] < sizes[-1]
    monkeypatch.setattr(embeddings, "token_counter", _counter)
    monkeypatch.setattr(embeddings, "max_tokens", lambda model_name = None: limit)
    word_count = lambda t: len(t.split())
    expected = [embeddings.clip_to_limit(text, word_count, limit) for _, text in chunks]
    assert any(cut for _, cut in expected) and not all(cut for _, cut in expected)
    models["model"] = NEW
    status = _run_job()
    sent = [t for m, t in models["encoded"] if m == NEW]
    assert sent == [[text for text, _ in expected]]
    assert status["clipped_chunks"] == sum(cut for _, cut in expected)
    assert calls["single"] == 0
    assert calls["many"][0] == len(chunks)
    assert len(calls["many"]) <= 2 + max(len(text) for _, text in chunks).bit_length()


def test_clip_many_matches_clip_to_limit_per_text():
    import random

    rng = random.Random(3407)
    texts = [
        " ".join(f"w{rng.randint(0, 99)}" for _ in range(rng.randint(0, 60))) for _ in range(40)
    ]
    word_count = lambda t: len(t.split())
    word_count.many = lambda ts: [len(t.split()) for t in ts]
    for limit in (None, 0, 1, 7, 30, 100):
        expected = [embeddings.clip_to_limit(t, word_count, limit) for t in texts]
        assert embeddings.clip_many_to_limit(texts, word_count, limit) == expected


def _count_scans(monkeypatch):
    calls = {"scan": 0, "one": 0}
    scan, one = reembed._stale_documents, reembed._stale_document

    def counted_scan(*args):
        calls["scan"] += 1
        return scan(*args)

    def counted_one(*args):
        calls["one"] += 1
        return one(*args)

    monkeypatch.setattr(reembed, "_stale_documents", counted_scan)
    monkeypatch.setattr(reembed, "_stale_document", counted_one)
    return calls


def test_a_job_scans_once_and_re_reads_only_the_next_document(models, tmp_path, monkeypatch):
    monkeypatch.setattr(reembed, "_RESCAN_SECONDS", 3600.0)
    ids = [_ingest(tmp_path, store.kb_scope("K20"), f"{n}.txt", f"text {n}") for n in "abcdef"]
    calls = _count_scans(monkeypatch)
    models["model"] = NEW
    assert ((job := _run_job())["status"], job["done"], job["remaining"]) == ("completed", 6, 0)
    # One for start()'s count, one for the job, one more that finds nothing left.
    assert calls["scan"] == 3 and calls["one"] <= 2 * len(ids)
    assert [t for m, [t] in models["encoded"] if m == NEW] == [f"text {n}" for n in "fedcba"]


def test_frequent_refresh_does_not_rescan_every_remaining_document(models, tmp_path, monkeypatch):
    monkeypatch.setattr(reembed, "_RESCAN_SECONDS", 0.0)
    for n in range(12):
        _ingest(tmp_path, store.kb_scope("K20a"), f"{n}.txt", f"text {n}")
    calls = _count_scans(monkeypatch)
    models["model"] = NEW

    job = _run_job()

    assert (job["status"], job["done"]) == ("completed", 12)
    # Initial count, job snapshot, and final empty scan. Refreshes inspect only new rows.
    assert calls["scan"] <= 3


@pytest.mark.parametrize("add_upload", [False, True], ids = ["archive_only", "mixed"])
def test_refresh_keeps_uploads_ahead_of_new_archives(models, tmp_path, monkeypatch, add_upload):
    monkeypatch.setattr(reembed, "_RESCAN_SECONDS", 0.0)
    monkeypatch.setitem(WIDTHS, OLD, WIDTHS[NEW])
    scope = store.kb_scope("K20c")
    archive = store.conversation_archive_scope("T20c")
    _ingest(tmp_path, scope, "a.txt", "waiting upload")
    _ingest(tmp_path, scope, "b.txt", "first upload")
    _ingest(tmp_path, archive, "c.txt", "waiting archive")
    calls = _count_scans(monkeypatch)

    def add_documents_during_encode(texts):
        if texts == ["first upload"]:
            if add_upload:
                _ingest(tmp_path, scope, "d.txt", "new upload")
            _ingest(tmp_path, archive, "e.txt", "new archive")
        return False

    models.update(model = NEW, fail = add_documents_during_encode)
    expected = (
        ["first upload"]
        + (["new upload"] if add_upload else [])
        + [
            "waiting upload",
            "new archive",
            "waiting archive",
        ]
    )

    job = _run_job()

    assert (job["status"], job["done"]) == ("completed", len(expected))
    assert [t for m, [t] in models["encoded"] if m == NEW] == expected
    assert calls["scan"] == 3


def test_refresh_notices_a_new_document_reusing_the_deleted_max_rowid(
    models, tmp_path, monkeypatch
):
    monkeypatch.setattr(reembed, "_RESCAN_SECONDS", 0.0)
    scope = store.kb_scope("K20b")
    ids = [_ingest(tmp_path, scope, f"{n}.txt", f"text {n}") for n in "abc"]
    late = []

    def replace_c_during_encode(texts):
        if texts == ["text c"] and not late:
            with _connect() as conn:
                store.delete_document(conn, ids[-1])
            late.append(_ingest(tmp_path, scope, "d.txt", "text d"))
            late.append(_ingest(tmp_path, scope, "e.txt", "text e"))
        return False

    models.update(model = NEW, fail = replace_c_during_encode)
    job = _run_job()

    assert (job["status"], job["done"]) == ("completed", 4)
    assert [t for m, [t] in models["encoded"] if m == NEW] == [
        "text c",
        "text e",
        "text d",
        "text b",
        "text a",
    ]


@pytest.mark.parametrize("rescan", [0.0, 3600.0], ids = ["scan_per_document", "one_scan"])
def test_documents_added_or_deleted_mid_job_end_as_with_a_scan_per_document(
    models, tmp_path, monkeypatch, rescan
):
    monkeypatch.setattr(reembed, "_RESCAN_SECONDS", rescan)
    monkeypatch.setitem(WIDTHS, OLD, WIDTHS[NEW])  # no width change dropping vectors
    scope = store.kb_scope("K21")
    ids = [_ingest(tmp_path, scope, f"{n}.txt", f"text {n}") for n in "abc"]
    late = []

    def delete_b_and_add_d_while_c_encodes(texts):
        if texts == ["text c"] and not late:
            with _connect() as c:
                store.delete_document(c, ids[1])
            late.append(_ingest(tmp_path, scope, "d.txt", "text d"))
        return False

    models.update(model = NEW, fail = delete_b_and_add_d_while_c_encodes)
    job = _run_job()
    assert (job["status"], job["done"], job["failed"], job["remaining"]) == ("completed", 3, 0, 0)
    new = embeddings.embedding_identity(NEW)
    assert [_row(d)[0] for d in (ids[0], ids[2], late[0])] == [new] * 3
    # Newest first: a document added mid-job waits for the next scan, at the latest the last one.
    expected = ["text c", "text a", "text d"] if rescan else ["text c", "text d", "text a"]
    assert [t for m, [t] in models["encoded"] if m == NEW] == expected


def test_a_model_switch_mid_job_scans_again(models, tmp_path, monkeypatch):
    monkeypatch.setattr(reembed, "_RESCAN_SECONDS", 3600.0)
    ids = [_ingest(tmp_path, store.kb_scope("K22"), f"{n}.txt", f"text {n}") for n in "abc"]
    calls = _count_scans(monkeypatch)
    switch_while_c_encodes = lambda texts: texts == ["text c"] and models.update(model = NEWER)
    models.update(model = NEW, fail = switch_while_c_encodes)
    assert ((job := _run_job())["status"], job["done"]) == ("completed", 3)
    assert {_row(d)[0] for d in ids} == {embeddings.embedding_identity(NEWER)}
    assert calls["scan"] == 4  # start(), the job, the switch, the empty end
