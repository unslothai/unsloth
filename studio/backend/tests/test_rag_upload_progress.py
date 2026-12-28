# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import runpy
import threading
import time
import weakref

import pytest

from core.rag import captioner, config, ingestion, parsers, store
from storage import rag_db
from .test_rag_upload_formats import EXTENSIONS, write_document


def test_captioning_is_opt_in(monkeypatch):
    monkeypatch.delenv("RAG_CAPTION_IMAGES", raising = False)
    assert runpy.run_path(config.__file__)["CAPTION_IMAGES"] is False
    monkeypatch.setenv("RAG_CAPTION_IMAGES", "1")
    assert runpy.run_path(config.__file__)["CAPTION_IMAGES"] is True


@pytest.mark.parametrize("fails", [False, True])
@pytest.mark.parametrize("extension", EXTENSIONS)
def test_duplicate_upload_follows_original_job(
    rag_home, stub_embeddings, monkeypatch, fails, extension
):
    from utils.paths import ensure_dir, rag_uploads_root

    uploads = ensure_dir(rag_uploads_root())
    original = write_document(uploads / f"report{extension}")
    duplicate = uploads / f"copy{extension}"
    duplicate.write_bytes(original.read_bytes())
    started, release = threading.Event(), threading.Event()
    parse = parsers.parse

    def blocked_parse(path):
        started.set()
        assert release.wait(5)
        if fails:
            raise ValueError("Cannot read document")
        return parse(path)

    monkeypatch.setattr(parsers, "parse", blocked_parse)
    scope = store.thread_scope("upload-test")
    doc_id, job_id = ingestion.start_ingestion(
        scope, None, "upload-test", original.name, str(original)
    )
    try:
        assert started.wait(5)
        duplicate_id, duplicate_job = ingestion.start_ingestion(
            scope, None, "upload-test", duplicate.name, str(duplicate)
        )
        assert duplicate_id == doc_id
        assert duplicate_job == job_id
        assert ingestion.get_job_status(duplicate_job)["status"] == "running"
        assert not duplicate.exists()
        assert original.exists()
    finally:
        release.set()
        events = list(ingestion.job_events(job_id))
    assert events[-1]["type"] == ("error" if fails else "complete")
    assert ingestion.get_job_status(job_id)["status"] == ("failed" if fails else "completed")


def test_same_path_dedup_keeps_original_file(rag_home, stub_embeddings):
    from utils.paths import ensure_dir, rag_uploads_root

    original = ensure_dir(rag_uploads_root()) / "report.txt"
    original.write_text("Quarterly revenue increased substantially.")
    scope = store.thread_scope("same-path")
    doc_id, _ = ingestion.start_ingestion(
        scope, None, "same-path", original.name, str(original), background = False
    )
    repeated_id, _ = ingestion.start_ingestion(
        scope, None, "same-path", original.name, str(original), background = False
    )
    assert repeated_id == doc_id
    assert original.exists()


def test_vision_progress_includes_empty_responses(monkeypatch):
    monkeypatch.setattr(captioner, "_caption_one", lambda *args: None)
    monkeypatch.setattr(captioner, "_ocr_one", lambda *args: None)
    figures = [parsers.ParsedImage(b"png", page, page) for page in (1, 2, 3)]
    caption_progress, ocr_progress = [], []
    assert (
        captioner.caption_images(
            figures,
            endpoint = ("http://local", "local"),
            on_progress = lambda done, total: caption_progress.append((done, total)),
        )
        == {}
    )
    assert (
        captioner.ocr_pages(
            {1: b"png", 2: b"png"},
            endpoint = ("http://local", "local"),
            on_progress = lambda done, total: ocr_progress.append((done, total)),
        )
        == {}
    )
    assert caption_progress == [(1, 3), (2, 3), (3, 3)]
    assert ocr_progress == [(1, 2), (2, 2)]


def test_indexing_reports_batches_and_keeps_text(rag_home, stub_embeddings, monkeypatch, tmp_path):
    monkeypatch.setattr(ingestion, "_EMBED_BATCH", 1)
    monkeypatch.setattr(config, "CHUNK_TOKENS", 4)
    monkeypatch.setattr(config, "CHUNK_OVERLAP", 0)
    path = tmp_path / "report.txt"
    path.write_text("alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima")
    scope = store.thread_scope("batch-progress")
    doc_id, job_id = ingestion.start_ingestion(
        scope, None, "batch-progress", path.name, str(path), background = False
    )
    events = list(ingestion.job_events(job_id))
    progress = [event["progress"] for event in events if event["type"] == "progress"]
    batches = [event for event in events if event.get("stage") == "embedding"]
    assert len(batches) >= 4
    assert progress == sorted(progress)
    assert events[-1]["type"] == "complete"
    conn = rag_db.get_connection()
    try:
        assert store.get_document(conn, doc_id)["num_chunks"] == 3
        assert store.search_lexical(conn, scope, "juliet", 5)
    finally:
        conn.close()


def test_figure_progress_arrives_before_render_and_after_every_tile(
    rag_home, stub_embeddings, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        parsers, "parse", lambda path: [parsers.Page("Revenue increased this quarter.", 1)]
    )
    monkeypatch.setattr(captioner, "vision_endpoint", lambda: ("http://local", "local"))
    monkeypatch.setattr(parsers, "pages_with_figures", lambda *args, **kwargs: [1])
    monkeypatch.setattr(captioner, "_caption_one", lambda *args: "chart: revenue up")
    events = []
    emit = ingestion._emit

    def record(job, event):
        if event is not None:
            events.append(event)
        emit(job, event)

    monkeypatch.setattr(ingestion, "_emit", record)

    def render(*args, **kwargs):
        assert events[-1]["stage"] == "captioning"
        return [parsers.ParsedImage(b"png", 1, 1)] * 5

    monkeypatch.setattr(parsers, "render_pdf_figure_tiles", render)
    path = tmp_path / "report.pdf"
    path.write_bytes(b"fixture")
    from core.rag import locators

    monkeypatch.setattr(locators, "pdf_regions_for_chunks", lambda *args: None)
    _, job_id = ingestion.start_ingestion(
        store.thread_scope("figures"),
        None,
        "figures",
        path.name,
        str(path),
        caption = True,
        ocr = False,
        background = False,
    )
    assert ingestion.get_job_status(job_id)["status"] == "completed"
    progress = [e["progress"] for e in events if e.get("stage") == "captioning"]
    assert len(progress) == 6
    assert all(a < b for a, b in zip(progress, progress[1:]))


def test_orphaned_duplicate_is_reindexed_instead_of_reported_complete(
    rag_home, stub_embeddings, tmp_path
):
    path = tmp_path / "orphan.txt"
    path.write_text("Revenue doubled this quarter.")
    scope = store.thread_scope("orphan")
    conn = rag_db.get_connection()
    try:
        original = store.create_document(
            conn,
            scope = scope,
            filename = path.name,
            sha256 = ingestion._sha256_file(str(path)),
            status = "pending",
            stored_path = str(path),
        )
    finally:
        conn.close()
    replacement, job = ingestion.start_ingestion(
        scope,
        None,
        "orphan",
        path.name,
        str(path),
        background = False,
    )
    assert replacement != original
    assert ingestion.get_job_status(job)["num_chunks"] > 0
    conn = rag_db.get_connection()
    try:
        assert store.get_document(conn, original) is None
        assert store.get_document(conn, replacement)["status"] == "completed"
    finally:
        conn.close()


@pytest.mark.parametrize("status", ["pending", "running"])
def test_failed_orphan_retry_retires_the_document_it_replaced(
    rag_home, stub_embeddings, monkeypatch, tmp_path, status
):
    """Startup repair only scans jobs, and nothing else would move a jobless orphan off pending."""
    path = tmp_path / "orphan.txt"
    path.write_text("Revenue doubled this quarter.")
    scope = store.thread_scope("orphan-failure")
    conn = rag_db.get_connection()
    try:
        original = store.create_document(
            conn,
            scope = scope,
            filename = path.name,
            sha256 = ingestion._sha256_file(str(path)),
            status = status,
            stored_path = str(path),
        )
    finally:
        conn.close()

    def unreadable(*_args, **_kwargs):
        raise ValueError("Cannot read document")

    monkeypatch.setattr(parsers, "parse", unreadable)
    replacement, job = ingestion.start_ingestion(
        scope,
        None,
        "orphan-failure",
        path.name,
        str(path),
        background = False,
    )
    assert replacement != original
    assert ingestion.get_job_status(job)["status"] == "failed"
    conn = rag_db.get_connection()
    try:
        assert store.get_document(conn, original) is None
        assert store.get_document(conn, replacement)["status"] == "failed"
    finally:
        conn.close()


def test_orphan_retry_losing_its_lease_still_retires_the_orphan(
    rag_home, stub_embeddings, monkeypatch, tmp_path
):
    """Only _new_job claims an ingestion lease, so after a lost lease nothing relaunches the retry."""
    path = tmp_path / "reclaimed.txt"
    path.write_text("Revenue doubled this quarter.")
    scope = store.thread_scope("orphan-reclaimed")
    conn = rag_db.get_connection()
    try:
        original = store.create_document(
            conn,
            scope = scope,
            filename = path.name,
            sha256 = ingestion._sha256_file(str(path)),
            status = "running",
            stored_path = str(path),
        )
    finally:
        conn.close()

    def reclaimed(*_args, **_kwargs):
        return False

    monkeypatch.setattr(ingestion.job_leases, "renew_owned", reclaimed)
    replacement, _ = ingestion.start_ingestion(
        scope,
        None,
        "orphan-reclaimed",
        path.name,
        str(path),
        background = False,
    )
    assert replacement != original
    conn = rag_db.get_connection()
    try:
        assert store.get_document(conn, original) is None
    finally:
        conn.close()
    rag_db.reconcile_orphaned_ingestion_jobs()
    conn = rag_db.get_connection()
    try:
        rows = conn.execute("SELECT status FROM documents WHERE scope=?", (scope,)).fetchall()
    finally:
        conn.close()
    assert not any(row["status"] in {"pending", "running"} for row in rows)


def test_failed_reindex_keeps_the_completed_document_it_replaced(
    rag_home, stub_embeddings, monkeypatch, tmp_path
):
    path = tmp_path / "stale.txt"
    path.write_text("Revenue doubled this quarter.")
    scope = store.thread_scope("stale-embedder")
    original, _ = ingestion.start_ingestion(
        scope, None, "stale-embedder", path.name, str(path), background = False
    )
    conn = rag_db.get_connection()
    try:
        conn.execute(
            "UPDATE documents SET embedding_model='other-embedder' WHERE id=?", (original,)
        )
        conn.commit()
    finally:
        conn.close()

    def unreadable(*_args, **_kwargs):
        raise ValueError("Cannot read document")

    monkeypatch.setattr(parsers, "parse", unreadable)
    replacement, job = ingestion.start_ingestion(
        scope, None, "stale-embedder", path.name, str(path), background = False
    )
    assert replacement != original
    assert ingestion.get_job_status(job)["status"] == "failed"
    conn = rag_db.get_connection()
    try:
        assert store.get_document(conn, original)["status"] == "completed"
    finally:
        conn.close()
    assert path.exists()


def test_orphan_retry_that_cannot_start_a_worker_retires_the_orphan(
    rag_home, stub_embeddings, monkeypatch, tmp_path
):
    path = tmp_path / "unstartable.txt"
    path.write_text("Revenue doubled this quarter.")
    scope = store.thread_scope("orphan-unstartable")
    conn = rag_db.get_connection()
    try:
        original = store.create_document(
            conn,
            scope = scope,
            filename = path.name,
            sha256 = ingestion._sha256_file(str(path)),
            status = "pending",
            stored_path = str(path),
        )
    finally:
        conn.close()

    def no_threads(*_args, **_kwargs):
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(ingestion.threading, "Thread", no_threads)
    with pytest.raises(RuntimeError):
        ingestion.start_ingestion(scope, None, "orphan-unstartable", path.name, str(path))
    conn = rag_db.get_connection()
    try:
        assert store.get_document(conn, original) is None
        rows = conn.execute("SELECT status FROM documents WHERE scope=?", (scope,)).fetchall()
    finally:
        conn.close()
    assert not any(row["status"] in {"pending", "running"} for row in rows)


def test_cancelling_an_orphan_retry_keeps_the_original_upload(rag_home, stub_embeddings):
    """The orphan holds the last copy of the upload, so fail its row rather than retire it."""
    from utils.paths import ensure_dir, rag_uploads_root

    uploads = ensure_dir(rag_uploads_root())
    original_file = uploads / "original.txt"
    original_file.write_text("Revenue doubled this quarter.")
    retry_file = uploads / "retry.txt"
    retry_file.write_bytes(original_file.read_bytes())
    scope = store.thread_scope("cancel-orphan")
    conn = rag_db.get_connection()
    try:
        original = store.create_document(
            conn,
            scope = scope,
            filename = original_file.name,
            sha256 = ingestion._sha256_file(str(original_file)),
            status = "pending",
            stored_path = str(original_file),
        )
    finally:
        conn.close()

    started, release = threading.Event(), threading.Event()
    parse = parsers.parse

    def blocked_parse(path):
        started.set()
        assert release.wait(5)
        return parse(path)

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(parsers, "parse", blocked_parse)
    try:
        replacement, job = ingestion.start_ingestion(
            scope, None, "cancel-orphan", retry_file.name, str(retry_file)
        )
        assert started.wait(5)
        conn = rag_db.get_connection()
        try:
            store.delete_document(conn, replacement)
        finally:
            conn.close()
        ingestion._remove_upload(str(retry_file))
    finally:
        release.set()
        list(ingestion.job_events(job))
        monkeypatch.undo()

    assert original_file.exists()
    conn = rag_db.get_connection()
    try:
        assert store.get_document(conn, original)["status"] == "failed"
    finally:
        conn.close()


def _upload(home, scope, name, **options):
    path = home / f"{scope[-1]}_{name}"
    path.write_text(f"shared words of {name}", encoding = "utf-8")
    return ingestion.start_ingestion(scope, None, None, name, str(path), **options)


@pytest.mark.parametrize("allowed, uploads", [(256, 32), (1024, 128), (1 << 20, 128), (-1, 128)])
def test_uploads_in_flight_follow_the_open_file_limit(monkeypatch, allowed, uploads):
    resource = pytest.importorskip("resource")
    monkeypatch.setattr(resource, "getrlimit", lambda _which: (allowed, allowed))
    assert ingestion._uploads_in_flight() == uploads


def test_indexing_waits_longer_than_a_request_for_the_write_lock(
    rag_home, stub_embeddings, monkeypatch
):
    waits, real = [], store.add_chunks

    def add_chunks(conn, *args, **kwargs):
        waits.append(conn.execute("PRAGMA busy_timeout").fetchone()[0])
        return real(conn, *args, **kwargs)

    monkeypatch.setattr(store, "add_chunks", add_chunks)
    _, job = _upload(rag_home, store.kb_scope("A"), "note.txt")
    list(ingestion.job_events(job))
    assert ingestion.get_job_status(job)["status"] == "completed" and waits == [60000]


def test_an_import_waiting_to_index_does_not_hold_up_an_upload(
    rag_home, stub_embeddings, monkeypatch
):
    monkeypatch.setattr(ingestion, "_UPLOADS_IN_FLIGHT", 2)
    # A worker an earlier test left behind still holds its own entry in the shared one.
    monkeypatch.setattr(ingestion, "_upload_slots", weakref.WeakValueDictionary())
    imported = threading.Semaphore(0)
    scopes = [store.kb_scope("A"), store.kb_scope("A"), store.kb_scope("B")]
    waiting = [
        _upload(rag_home, scope, f"import{n}.txt", stage_slots = imported)[1]
        for n, scope in enumerate(scopes)
    ]
    workers = [ingestion._workers[job] for job in waiting]
    try:
        assert len(ingestion._upload_slots) == 1
        _, job = _upload(rag_home, scopes[0], "own.txt")
        list(ingestion.job_events(job))
        assert ingestion.get_job_status(job)["status"] == "completed"
        assert {ingestion.get_job_status(job)["status"] for job in waiting} == {"pending"}
    finally:
        imported.release()
    for worker in workers:
        worker.join(60)
    assert {ingestion.get_job_status(job)["status"] for job in waiting} == {"completed"}


def test_scans_wait_for_the_vision_model_before_their_request_starts(
    rag_home, stub_embeddings, monkeypatch
):
    from .test_rag_ocr_fallback import _image_only_pdf

    monkeypatch.setattr(captioner, "vision_endpoint", lambda: ("http://local", "local"))
    monkeypatch.setattr(captioner, "vision_slots", lambda: 1, raising = False)
    monkeypatch.setattr(parsers, "render_pdf_pages", lambda path, *_a, **_k: {1: path})
    release, lock, running, peak, order = threading.Event(), threading.Lock(), 0, 0, []

    def ocr(_url, _model, path, _timeout):
        nonlocal running, peak
        with lock:
            order.append(path)
            running += 1
            peak = max(peak, running)
        assert release.wait(60)
        with lock:
            running -= 1
        return "words on the scan"

    monkeypatch.setattr(captioner, "_ocr_one", ocr)
    jobs, workers = [], []

    def add(scope, name):
        path = rag_home / name
        _image_only_pdf(path)
        path.write_bytes(path.read_bytes() + b"%" + name.encode())
        jobs.append(ingestion.start_ingestion(scope, None, None, name, str(path))[1])
        workers.append(ingestion._workers[jobs[-1]])

    def until(ready):
        deadline = time.monotonic() + 30
        while not ready():
            assert time.monotonic() < deadline
            time.sleep(0.01)

    try:
        for n in range(4):
            add(store.kb_scope("A"), f"folder{n}.pdf")
        until(lambda: all(ingestion.get_job_status(job)["stage"] == "ocr" for job in jobs))
        until(lambda: order)
        time.sleep(0.2)
        assert peak == 1
        add(store.thread_scope("B"), "chat.pdf")
        until(lambda: sum(ingestion._vision_turns._waiting.values()) == 4)
    finally:
        release.set()
    for worker in workers:
        worker.join(60)
    assert {ingestion.get_job_status(job)["status"] for job in jobs} == {"completed"}
    assert peak == 1 and len(order) == 5 and "chat" in order[1]
    assert not ingestion._vision_turns._running and not ingestion._vision_turns._waiting


def test_a_folder_of_uploads_indexes_a_bounded_number_at_once(
    rag_home, stub_embeddings, monkeypatch
):
    monkeypatch.setattr(ingestion, "_UPLOADS_IN_FLIGHT", 3, raising = False)
    # Its own: a worker an earlier test left running still holds a slot in the shared one.
    monkeypatch.setattr(ingestion, "_upload_slots", weakref.WeakValueDictionary())
    release, full, lock = threading.Event(), threading.Event(), threading.Lock()
    running = {"now": 0, "peak": 0}
    real = parsers.parse

    def slow(path, *args, **kwargs):
        if "A_" not in path:
            return real(path, *args, **kwargs)
        with lock:
            running["now"] += 1
            running["peak"] = max(running["peak"], running["now"])
            if running["now"] >= 3:
                full.set()
        try:
            assert release.wait(60)
            return real(path, *args, **kwargs)
        finally:
            with lock:
                running["now"] -= 1

    monkeypatch.setattr(parsers, "parse", slow)
    # Every thread, not ``_workers``: a finished job leaves that before it gives up its slot.
    workers, real_thread = [], ingestion.account_thread

    def account_thread(*args, **kwargs):
        workers.append(real_thread(*args, **kwargs))
        return workers[-1]

    monkeypatch.setattr(ingestion, "account_thread", account_thread)
    many, chat = store.kb_scope("A"), store.thread_scope("B")
    try:
        started = [_upload(rag_home, many, f"{n}.txt") for n in range(12)]
        assert full.wait(30)
        chat_doc, chat_job = _upload(rag_home, chat, "chat.txt")
        list(ingestion.job_events(chat_job))
        assert ingestion.get_job_status(chat_job)["status"] == "completed"
        states = [ingestion.get_job_status(job)["status"] for _, job in started]
        assert states.count("running") == 3 and states.count("pending") == 9
        assert all(ingestion.job_worker_alive(job) for _, job in started)
        waiting = [n for n, state in enumerate(states) if state == "pending"]
        assert _upload(rag_home, many, f"{waiting[0]}.txt") == started[waiting[0]]
        conn = rag_db.get_connection()
        try:
            store.delete_document(conn, started[waiting[1]][0])
        finally:
            conn.close()
    finally:
        release.set()
    for worker in workers:
        worker.join(60)
    assert len(workers) == 13 and not any(worker.is_alive() for worker in workers)
    assert running["peak"] == 3
    states = [ingestion.get_job_status(job)["status"] for _, job in started]
    assert states.count("completed") == 11 and states[waiting[1]] == "cancelled"
    conn = rag_db.get_connection()
    try:
        assert len(store.search_lexical(conn, many, "shared", 50)) == 11
    finally:
        conn.close()
    assert not ingestion._upload_slots
