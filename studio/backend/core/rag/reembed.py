# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Re-embeds docs indexed under a different embedder (dense search skips them) from stored chunk
text, keeping ids; one job per account; follows current model, so a mid-job switch is absorbed."""

from __future__ import annotations

from core.training.account_jobs import account_is_retired, account_key
from utils.account_context import account_thread
import collections
import json
import logging
import os
import re
import threading
import time
import uuid

from core.rag import account_db as rag_db

from . import config, embeddings, ingestion, store

logger = logging.getLogger(__name__)

# An embedder that cannot load fails every document; stop instead of failing them one by one.
_MAX_CONSECUTIVE_FAILURES = 3
_RETIRE_JOIN_SECONDS = 10.0

_jobs: dict = {}
_checked: set = set()
_lock = threading.Lock()


class _Stopped(Exception):
    pass


class _Job:
    def __init__(self, identity: str | None = None) -> None:
        self.id = str(uuid.uuid4())
        # Set on automatic jobs: they write this vector space only and stop on a model switch or fallback.
        self.identity = identity
        self.status = "running"
        self.done = 0
        self.failed = 0
        self.remaining = 0
        self.clipped_chunks = 0
        self.current = 0.0
        self.error: str | None = None
        self.stop = threading.Event()
        self.thread: threading.Thread | None = None

    def snapshot(self) -> dict:
        finished = self.done + self.failed
        total = finished + self.remaining
        return {
            "id": self.id,
            "status": self.status,
            "done": self.done,
            "failed": self.failed,
            "remaining": self.remaining,
            "clipped_chunks": self.clipped_chunks,
            "progress": 1.0 if not total else min(1.0, (finished + self.current) / total),
            "error": self.error,
        }


# Chunks, not num_chunks, which archived conversation turns leave at 0.
_ELIGIBLE_DOCUMENT = (
    "d.status='completed' "
    "AND EXISTS (SELECT 1 FROM chunks c WHERE c.document_id=d.id) AND NOT EXISTS "
    "(SELECT 1 FROM linked_folder_retired_scopes r WHERE r.scope=d.scope) "
    "AND (d.linked_folder_id IS NULL OR EXISTS "
    "(SELECT 1 FROM linked_folder_files ff WHERE ff.document_id=d.id))"
)
_DOCUMENT_SELECT = "SELECT id, scope, embedding_model, status FROM documents d WHERE "
_DOCUMENT_ORDER = (
    " ORDER BY d.scope LIKE 'convarchive#_%' ESCAPE '#', d.created_at DESC, d.rowid DESC"
)
_INGESTING_DOCUMENT = "d.status IN ('pending','running')"
_REFRESH_DOCUMENT = f"({_INGESTING_DOCUMENT} OR ({_ELIGIBLE_DOCUMENT}))"
# Between refreshes, only the next queued document is re-read.
_RESCAN_SECONDS = 1.0


def _collect_stale_documents(
    rows, identity: str, pending_upload_ids: set[str] | None
) -> list[dict]:
    if pending_upload_ids is not None:
        pending_upload_ids.clear()
    stale = []
    for row in rows:
        if row["status"] == "completed":
            if not config.embedding_identity_matches(row["embedding_model"], identity):
                stale.append(dict(row))
        elif pending_upload_ids is not None:
            pending_upload_ids.add(row["id"])
    return stale


def _stale_documents(
    conn,
    identity: str,
    pending_upload_ids: set[str] | None = None,
) -> list[dict]:
    """List stale documents and optionally capture unfinished uploads in the same scan."""
    predicate = _ELIGIBLE_DOCUMENT if pending_upload_ids is None else _REFRESH_DOCUMENT
    rows = conn.execute(_DOCUMENT_SELECT + predicate + _DOCUMENT_ORDER).fetchall()
    return _collect_stale_documents(rows, identity, pending_upload_ids)


def _new_stale_documents(
    conn, identity: str, after_rowid: int, through_rowid: int, pending_upload_ids: set[str]
) -> list[dict]:
    """Find newly inserted or completed documents and keep tracking unfinished uploads."""
    if after_rowid == through_rowid and not pending_upload_ids:
        return []
    candidates = "d.rowid>? AND d.rowid<=?"
    params = (after_rowid, through_rowid)
    if pending_upload_ids:
        candidates += " OR d.id IN (SELECT value FROM json_each(?))"
        params += (json.dumps(list(pending_upload_ids)),)
    rows = conn.execute(
        _DOCUMENT_SELECT + f"({candidates}) AND {_REFRESH_DOCUMENT}" + _DOCUMENT_ORDER,
        params,
    ).fetchall()
    return _collect_stale_documents(rows, identity, pending_upload_ids)


def _stale_document(conn, document_id: str, identity: str) -> dict | None:
    """The one document as _stale_documents would list it, or None once it is not stale."""
    row = conn.execute(
        _DOCUMENT_SELECT + _ELIGIBLE_DOCUMENT + " AND d.id=?", (document_id,)
    ).fetchone()
    if row is None or config.embedding_identity_matches(row["embedding_model"], identity):
        return None
    return dict(row)


def stale_counts() -> dict:
    """How many uploaded documents and archived conversation turns need re-embedding."""
    identity = embeddings.embedding_identity(config.effective_embedding_model())
    conn = rag_db.get_connection()
    try:
        rows = _stale_documents(conn, identity)
    finally:
        conn.close()
    archived = sum(r["scope"].startswith(store.CONVERSATION_ARCHIVE_PREFIX) for r in rows)
    return {"documents": len(rows) - archived, "archived": archived}


_STAMP = re.compile(r" at (\d+:\d{2}(?::\d{2})?)(?=: |$)")


def _frame_stamp(text: str) -> str | None:
    match = _STAMP.search(text)
    return match.group(1) if match else None


def _media_vectors(rows, stored, model: str, on_progress):
    if not rows or any(row["kind"] not in ("image", "video") for row in rows):
        return None, None
    from . import media

    path = stored["stored_path"] if stored else None
    try:
        items = media.items(path, "") if path and os.path.isfile(path) else []
        stamps = [_frame_stamp(i.text) for i in items]
        # Changed frame settings move the samples; keep each vector with its stored timestamp.
        if len(items) != len(rows) or (
            rows[0]["kind"] == "video" and stamps != [_frame_stamp(r["text"]) for r in rows]
        ):
            return None, None
        return ingestion.embed_media([item.jpeg for item in items], model, on_progress)
    except media.MediaEmbeddingUnsupported:
        return None, None


def _reembed_document(job: _Job, doc: dict, model: str, vec_rowids: dict) -> bool:
    conn = rag_db.get_connection()
    try:
        rows = conn.execute(
            "SELECT id, text, kind FROM chunks WHERE document_id=? ORDER BY chunk_index",
            (doc["id"],),
        ).fetchall()
        stored = conn.execute(
            "SELECT stored_path FROM documents WHERE id=?", (doc["id"],)
        ).fetchone()
        # One partition scan per scope and job, not per document: vec0 does not index chunk_id.
        if doc["scope"] not in vec_rowids:
            vec_rowids[doc["scope"]] = store.vec_rowids_by_document(conn, doc["scope"])
    finally:
        conn.close()
    # Per document: an ST failure can hand the model to llama-server, whose tokenizer and limit differ.
    count, limit = embeddings.token_counter(model), embeddings.max_tokens(model)
    clips = embeddings.clip_many_to_limit([row["text"] for row in rows], count, limit)
    texts = [text for text, _ in clips]
    clipped = sum(cut for _, cut in clips)

    def on_progress(done: int, total: int) -> None:
        if job.stop.is_set() or account_is_retired():
            raise _Stopped
        job.current = done / total

    vectors, identity = _media_vectors(rows, stored, model, on_progress)
    if vectors is None:
        vectors, identity = ingestion._embed_all(texts, model, on_progress)
    if job.identity is not None and identity != job.identity:
        raise _Stopped
    conn = rag_db.get_connection()
    try:
        swapped = store.replace_document_vectors(
            conn,
            doc["id"],
            doc["embedding_model"],
            [r["id"] for r in rows],
            vectors,
            identity,
            model,
            vec_rowids[doc["scope"]],
        )
    finally:
        conn.close()
    if swapped:
        job.done += 1
        job.remaining -= 1
        job.clipped_chunks += clipped
        if clipped:
            logger.info(
                "re-embedded document %s with %d of %d chunks clipped to %s tokens",
                doc["id"],
                clipped,
                len(rows),
                limit,
            )
    return swapped


def _run(job: _Job) -> None:
    # Per model: a failed document is not retried; a refused one only once the row it read changes.
    failed: set[tuple[str, str]] = set()
    refused: set[tuple[str, str | None, str]] = set()
    failures = 0

    def pending(d: dict, identity: str) -> bool:
        failed_before = (d["id"], identity) in failed
        return not failed_before and (d["id"], d["embedding_model"], identity) not in refused

    documents: collections.deque[str] = collections.deque()
    archives: collections.deque[str] = collections.deque()

    def queue_for(d: dict) -> collections.deque[str]:
        return archives if d["scope"].startswith(store.CONVERSATION_ARCHIVE_PREFIX) else documents

    queued_ids: set[str] = set()
    pending_upload_ids: set[str] = set()
    scanned_for, scanned_at, last_rowid, last_top_id = None, 0.0, 0, None
    vec_rowids: dict[str, dict[str, list[int]]] = {}
    try:
        while True:
            if job.stop.is_set() or account_is_retired():
                raise _Stopped
            model = config.effective_embedding_model()
            identity = embeddings.embedding_identity(model)
            if job.identity is not None and identity != job.identity:
                raise _Stopped
            conn = rag_db.get_connection()
            try:
                doc = None
                if identity == scanned_for:
                    while (documents or archives) and doc is None:
                        queue = documents or archives
                        doc = _stale_document(conn, queue[0], identity)
                        if doc is None or not pending(doc, identity):
                            doc = None
                            queued_ids.discard(queue.popleft())
                    if doc is not None and time.monotonic() - scanned_at >= _RESCAN_SECONDS:
                        # Read the watermark and eligibility from the same SQLite snapshot.
                        conn.execute("BEGIN")
                        top = conn.execute(
                            "SELECT rowid, id FROM documents ORDER BY rowid DESC LIMIT 1"
                        ).fetchone()
                        through_rowid, top_id = (top["rowid"], top["id"]) if top else (0, None)
                        old_top_removed = (
                            last_top_id is not None
                            and top_id != last_top_id
                            and conn.execute(
                                "SELECT 1 FROM documents WHERE id=?", (last_top_id,)
                            ).fetchone()
                            is None
                        )
                        if (
                            through_rowid < last_rowid
                            or (through_rowid == last_rowid and top_id != last_top_id)
                            or old_top_removed
                        ):
                            # SQLite can reuse the deleted largest rowid, then advance
                            # beyond it. Its replacement is outside the incremental range.
                            doc = None
                        else:
                            added = [
                                d
                                for d in _new_stale_documents(
                                    conn, identity, last_rowid, through_rowid, pending_upload_ids
                                )
                                if pending(d, identity) and d["id"] not in queued_ids
                            ]
                            if job.identity is not None and not _upgraded_from_llama(
                                added, job.identity
                            ):
                                # An automatic upgrade must reject a mixed batch before
                                # writing even its first eligible document.
                                raise _Stopped
                            last_rowid, last_top_id = through_rowid, top_id
                            if added:
                                # Keep the snapshot's document-before-archive priority.
                                for d in reversed(added):
                                    queue_for(d).appendleft(d["id"])
                                    queued_ids.add(d["id"])
                                if queue_for(added[0]) is (documents or archives):
                                    doc = added[0]
                        scanned_at = time.monotonic()
                if doc is None:
                    # Also once the snapshot runs out: documents that went stale meanwhile follow.
                    if not conn.in_transaction:
                        conn.execute("BEGIN")
                    top = conn.execute(
                        "SELECT rowid, id FROM documents ORDER BY rowid DESC LIMIT 1"
                    ).fetchone()
                    last_rowid, last_top_id = (top["rowid"], top["id"]) if top else (0, None)
                    # Ingestion assigns a rowid before parsing; completing it does not move it.
                    stale = [
                        d
                        for d in _stale_documents(conn, identity, pending_upload_ids)
                        if pending(d, identity)
                    ]
                    documents.clear()
                    archives.clear()
                    queued_ids.clear()
                    for d in stale:
                        queue_for(d).append(d["id"])
                        queued_ids.add(d["id"])
                    scanned_for, scanned_at = identity, time.monotonic()
                    doc = stale[0] if stale else None
                else:
                    stale = [doc]
            finally:
                conn.close()
            if job.identity is not None and not _upgraded_from_llama(stale, job.identity):
                raise _Stopped
            job.remaining = len(queued_ids)
            if doc is None:
                job.status = "completed"
                return
            job.current = 0.0
            try:
                if not _reembed_document(job, doc, model, vec_rowids):
                    refused.add((doc["id"], doc["embedding_model"], identity))
                failures = 0
            except _Stopped:
                raise
            except embeddings.EmbeddingModelDownloadRequiredError as exc:
                # The model, not the document: every other document would fail the same way.
                job.error = str(exc)
                job.status = "failed"
                return
            except Exception as exc:  # noqa: BLE001 - one bad document must not end the job
                logger.warning("re-embedding document %s failed", doc["id"], exc_info = True)
                failed.add((doc["id"], identity))
                job.failed += 1
                job.remaining -= 1
                job.error = str(exc)
                failures += 1
                if failures >= _MAX_CONSECUTIVE_FAILURES:
                    job.status = "failed"
                    return
    except _Stopped:
        job.status = "cancelled"
    except Exception as exc:  # noqa: BLE001 - surface any failure to the client
        logger.exception("re-embed job %s failed", job.id)
        job.error = str(exc)
        job.status = "failed"
    finally:
        job.current = 0.0


def start(identity: str | None = None) -> dict:
    """Start re-embedding this account's stale documents, or return the job already running."""
    if account_is_retired():
        raise RuntimeError("Account is retired")
    key = account_key("reembed")
    with _lock:
        job = _jobs.get(key)
        if job is not None and job.status == "running":
            if identity is None:
                # A Re-embed click adopts an automatic job, which then follows the current model.
                job.identity = None
            return job.snapshot()
        job = _Job(identity)
        job.remaining = sum(stale_counts().values())
        job.thread = account_thread(target = _run, args = (job,), daemon = True)
        _jobs[key] = job
        # Before the worker runs: a job that ends at once must still read as started to the client.
        started = job.snapshot()
        # Under the lock, so retirement never finds a registered job it cannot join yet.
        job.thread.start()
    return started


def _upgraded_from_llama(stale: list[dict], identity: str) -> bool:
    """Every stale document is this identity's model written by llama-server."""
    model = config.embedding_identity_model(identity)
    return all(
        d["embedding_model"].startswith("llama-server:")
        and config.embedding_identity_model(d["embedding_model"]) == model
        for d in stale
    )


def start_after_backend_change(identity: str) -> None:
    """Re-embed on its own only after an upgrade moved the same model from llama-server to
    sentence-transformers; a runtime fallback the other way must not overwrite the ST vectors."""
    if not identity.startswith("sentence-transformers:"):
        return
    key = account_key("reembed")
    with _lock:
        if (key, identity) in _checked or key in _jobs:
            return
        _checked.add((key, identity))
    model = config.embedding_identity_model(identity)
    if model != config.effective_embedding_model():
        return
    conn = rag_db.get_connection()
    try:
        stale = _stale_documents(conn, identity)
    finally:
        conn.close()
    if stale and _upgraded_from_llama(stale, identity):
        start(identity)


def status() -> dict | None:
    with _lock:
        job = _jobs.get(account_key("reembed"))
    return job.snapshot() if job is not None else None


def cancel() -> dict | None:
    with _lock:
        job = _jobs.get(account_key("reembed"))
    if job is None:
        return None
    job.stop.set()
    return job.snapshot()


def retire_account_reembed() -> None:
    """Stop this account's job before its storage moves."""
    key = account_key("reembed")
    with _lock:
        job = _jobs.get(key)
    if job is None or job.thread is None:
        return
    job.stop.set()
    if job.thread is not threading.current_thread():
        job.thread.join(timeout = _RETIRE_JOIN_SECONDS)
        if job.thread.is_alive():
            # Left registered, so a retried retirement waits for it again.
            raise RuntimeError("Retired account re-embed job has not stopped")
    with _lock:
        _jobs.pop(key, None)
