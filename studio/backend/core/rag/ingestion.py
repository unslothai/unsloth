# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Threaded in-process ingestion (parse, chunk, embed, store); start_ingestion returns (document_id,
job_id) at once; docs dedupe by content hash per scope."""

from __future__ import annotations

from core.training.account_jobs import account_is_retired, account_key, account_path
from utils.account_context import account_thread, current_account
import hashlib
import json
import logging
import os
import queue
import re
import shutil
import threading
import time
import uuid
import weakref
from collections import Counter
from collections.abc import Callable
from contextlib import closing, contextmanager

from core.rag import account_db as rag_db

from . import captioner, chunking, config, embeddings, job_leases, media, parsers, pdf_ocr, store
from .page_text import merge_page_text

logger = logging.getLogger(__name__)

# Per-job event queues, drained by job_events; None ends the stream.
_jobs: dict[str, "queue.Queue"] = {}
_workers: dict[str, threading.Thread] = {}
_jobs_lock = threading.Lock()


def _uploads_in_flight() -> int:
    """An eighth of the open files allowed, since an upload holds up to three."""
    try:
        import resource
    except ImportError:
        return 128
    allowed = resource.getrlimit(resource.RLIMIT_NOFILE)[0]
    return min(128, max(1, allowed // 8)) if allowed >= 0 else 128


# Slots are per destination, not global. Weak: a semaphore lives only while a worker holds or awaits it.
_UPLOADS_IN_FLIGHT = _uploads_in_flight()
_upload_slots: "weakref.WeakValueDictionary" = weakref.WeakValueDictionary()

_EMBED_BATCH = 64
# Only waits while some document is still parsing.
_EMBED_LINGER_SECONDS = 0.2
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")

# The timeout lets the generator notice a gone client or a worker that died without the None sentinel.
_SSE_POLL_SECONDS = 1.0
_TERMINAL_JOB_STATUSES = {"completed", "failed", "cancelled"}

_RETIRE_JOIN_SECONDS = 10.0


class _IngestionCancelled(Exception):
    pass


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _remove_upload(stored_path: str | None, *, keep_path: str | None = None) -> None:
    if not stored_path:
        return
    try:
        target = os.path.realpath(stored_path)
        if keep_path is not None:
            if target == os.path.realpath(keep_path):
                return
            # Case aliases can name the same file on macOS and Windows.
            try:
                if os.path.samefile(target, keep_path):
                    return
            except OSError:
                pass
        from utils.paths import rag_uploads_root

        uploads = os.path.realpath(str(rag_uploads_root()))
        if os.path.isfile(target) and os.path.commonpath([uploads, target]) == uploads:
            os.remove(target)
    except Exception:  # noqa: BLE001 - upload cleanup must not block ingestion.
        logger.warning("failed to remove RAG upload %s", stored_path, exc_info = True)


def _copy_upload(stored_path: str | None) -> str | None:
    if not stored_path or not os.path.isfile(stored_path):
        return None
    from utils.paths import ensure_dir, rag_uploads_root

    ext = os.path.splitext(stored_path)[1].lower()
    target = str(ensure_dir(rag_uploads_root()) / f"{uuid.uuid4().hex}{ext}")
    try:
        shutil.copyfile(stored_path, target)
    except OSError:
        _remove_upload(target)
        raise
    return target


def _emit(job_id: str, event: dict) -> None:
    with _jobs_lock:
        q = _jobs.get(account_key(job_id))
    if q is not None:
        q.put(event)


def _set_job(
    conn,
    job_id: str,
    *,
    status: str | None = None,
    stage: str | None = None,
    progress: float | None = None,
    error: str | None = None,
) -> None:
    conn.execute(
        "UPDATE ingestion_jobs SET "
        "status=COALESCE(?, status), "
        "stage=COALESCE(?, stage), "
        "progress=COALESCE(?, progress), "
        "error=COALESCE(?, error) "
        "WHERE id=?",
        (status, stage, progress, error, job_id),
    )
    conn.commit()


def _progress(conn, job_id: str, stage: str, progress: float) -> None:
    # folder_sync imports this module, so import it lazily.
    from . import folder_sync

    # Before the checks below, so they see what happened during a chat. Never inside a write transaction.
    if not conn.in_transaction:
        folder_sync.wait_while_chat_busy()
    if account_is_retired():
        raise job_leases.JobLeaseLost("Account is retired")
    if folder_sync.is_cancel_requested(getattr(folder_sync._worker_state, "folder_id", None)):
        # Terminal, so the folder cleanup can prune the row with the document it discards.
        _set_job(conn, job_id, status = "cancelled", stage = "cancelled")
        _emit(job_id, {"type": "error", "stage": "cancelled"})
        raise _IngestionCancelled
    if not job_leases.renew_owned(conn, job_leases.INGESTION, job_id):
        raise job_leases.JobLeaseLost("Ingestion job lease was reclaimed")
    _set_job(conn, job_id, status = "running", stage = stage, progress = progress)
    _emit(job_id, {"type": "progress", "stage": stage, "progress": progress})


class _VisionTurns:
    """Uploads wait here because waiting in the vision server's queue would eat the request's timeout."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._running = 0
        self._waiting: Counter = Counter()
        self._last_turn: dict = {}

    def _may_start(self, key) -> bool:
        return self._running < captioner.vision_slots() and key == min(
            self._waiting, key = lambda waiting: self._last_turn.get(waiting, 0)
        )

    @contextmanager
    def turn(self, scope: str):
        from . import folder_sync

        # A linked folder runs few at once, and would hold its turn while it pauses for a chat.
        if getattr(folder_sync._worker_state, "folder_id", None) is not None:
            yield
            return
        key = account_key(scope)
        with self._cond:
            self._waiting[key] += 1
            self._cond.wait_for(lambda: self._may_start(key))
            self._waiting -= Counter([key])
            self._last_turn[key] = max(self._last_turn.values(), default = 0) + 1
            self._running += 1
            self._cond.notify_all()
        try:
            if account_is_retired():
                raise job_leases.JobLeaseLost("Account is retired")
            yield
        finally:
            with self._cond:
                self._running -= 1
                if not self._waiting:
                    self._last_turn.clear()
                self._cond.notify_all()


_vision_turns = _VisionTurns()


def _abort_if_document_deleted(conn, job_id: str, document_id: str) -> bool:
    """Begins the write transaction first, so no delete slips between check and write."""
    conn.execute("BEGIN IMMEDIATE")
    if not account_is_retired() and store.get_document(conn, document_id) is not None:
        return False
    conn.rollback()
    _set_job(conn, job_id, status = "cancelled", stage = "done", progress = 1.0)
    _emit(job_id, {"type": "error", "stage": "cancelled", "error": "Document was deleted"})
    return True


class _EmbedRequest:
    def __init__(self, texts: list[str], model_name: str | None) -> None:
        self.texts = texts
        self.model_name = model_name
        # The encode runs as whichever caller took the batch, so batches never mix accounts or models.
        self.key = account_key(model_name or "")
        self.vectors: list = [None] * len(texts)
        self.scheduled = 0
        self.filled = 0
        self.identity: str | None = None
        self.changed = False
        self.error: BaseException | None = None

    @property
    def done(self) -> bool:
        return self.error is not None or self.filled == len(self.texts)


class _EmbedQueue:
    """Has no thread of its own: a waiting caller encodes the next batch for everyone."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._pending: list[_EmbedRequest] = []
        # Keys with a batch in flight: one at a time per account and model.
        self._encoding: set = set()
        # Documents still parsing per key: only those can join that key's batch.
        self._expected: dict = {}

    def expect(self, model_name: str | None = None) -> None:
        key = account_key(model_name or "")
        with self._cond:
            self._expected[key] = self._expected.get(key, 0) + 1

    def unexpect(self, model_name: str | None = None) -> None:
        key = account_key(model_name or "")
        with self._cond:
            left = self._expected.get(key, 0) - 1
            if left > 0:
                self._expected[key] = left
            else:
                self._expected.pop(key, None)
            self._cond.notify_all()

    def _queued(self, key) -> int:
        return sum(
            len(request.texts) - request.scheduled
            for request in self._pending
            if request.key == key
        )

    def _linger(self, key) -> None:
        deadline = time.monotonic() + _EMBED_LINGER_SECONDS
        while self._expected.get(key, 0) > 0 and self._queued(key) < _EMBED_BATCH:
            left = deadline - time.monotonic()
            if left <= 0:
                return
            self._cond.wait(left)

    def _take(self, key) -> list[tuple[_EmbedRequest, int, int]]:
        # Shared across requests: one document cannot stall others' progress or cancel checks.
        requests = [request for request in self._pending if request.key == key]
        room = max(1, _EMBED_BATCH)
        pieces = []
        while room and requests:
            share = max(1, room // len(requests))
            for request in list(requests):
                if not room:
                    break
                start = request.scheduled
                end = min(len(request.texts), start + min(share, room))
                pieces.append((request, start, end))
                request.scheduled = end
                room -= end - start
                if end == len(request.texts):
                    requests.remove(request)
                    self._pending.remove(request)
        return pieces

    @staticmethod
    def _encode(pieces, model_name):
        texts = [text for request, start, end in pieces for text in request.texts[start:end]]
        return embeddings.encode_with_identity(texts, model_name = model_name, normalize = True)

    def _land(self, request: _EmbedRequest, start: int, end: int, vectors, identity) -> None:
        request.vectors[start:end] = list(vectors)
        request.filled += end - start
        request.changed = request.changed or (
            request.identity is not None and identity != request.identity
        )
        request.identity = identity

    def _fail(self, request: _EmbedRequest, exc: BaseException) -> None:
        request.error = exc
        if request in self._pending:
            self._pending.remove(request)

    def _run_batch(self, pieces) -> None:
        """A failed shared batch retries each document alone, so one bad document fails only itself."""
        model_name = pieces[0][0].model_name
        try:
            vectors, identity = self._encode(pieces, model_name)
        except Exception as exc:  # noqa: BLE001 - delivered to the owning documents
            if len({id(request) for request, _, _ in pieces}) == 1:
                with self._cond:
                    for request, _, _ in pieces:
                        self._fail(request, exc)
                return
            for piece in pieces:
                request, start, end = piece
                try:
                    vectors, identity = self._encode([piece], model_name)
                except Exception as piece_exc:  # noqa: BLE001
                    with self._cond:
                        self._fail(request, piece_exc)
                else:
                    with self._cond:
                        self._land(request, start, end, vectors, identity)
            return
        offset = 0
        with self._cond:
            for request, start, end in pieces:
                width = end - start
                self._land(request, start, end, vectors[offset : offset + width], identity)
                offset += width

    def embed(
        self,
        texts: list[str],
        model_name: str | None,
        on_progress: Callable[[int, int], None] | None = None,
    ):
        """A full batch never lingers: its caller keeps a parse slot and would stall the documents it waits for."""
        request = _EmbedRequest(texts, model_name)
        may_wait = len(texts) < _EMBED_BATCH
        reported = 0
        with self._cond:
            self._pending.append(request)
            self._cond.notify_all()
        try:
            while True:
                if on_progress is not None and request.filled > reported:
                    reported = request.filled
                    on_progress(reported, len(texts))
                with self._cond:
                    if request.done:
                        break
                    if request.key in self._encoding or request not in self._pending:
                        self._cond.wait()
                        continue
                    self._encoding.add(request.key)
                    if may_wait:
                        self._linger(request.key)
                    pieces = self._take(request.key)
                try:
                    self._run_batch(pieces)
                except BaseException as exc:
                    # Never leave another document waiting on a slice that will not land.
                    with self._cond:
                        for owner, _, _ in pieces:
                            if not owner.done:
                                self._fail(owner, exc)
                    raise
                finally:
                    with self._cond:
                        self._encoding.discard(request.key)
                        self._cond.notify_all()
        finally:
            with self._cond:
                if request in self._pending:
                    self._pending.remove(request)
                    self._cond.notify_all()
        if request.error is not None:
            raise request.error
        return request.vectors, request.identity, request.changed


_embed_queue = _EmbedQueue()


def _embed_pass(
    texts: list[str],
    model_name: str | None,
    on_progress: Callable[[int, int], None] | None = None,
):
    """changed is True when the embedder swapped part way, so the vectors span two spaces."""
    if not texts:
        return [], embeddings.embedding_identity(model_name), False
    if embeddings.batches_across_documents(model_name):
        vectors, identity, changed = _embed_queue.embed(texts, model_name, on_progress)
        return vectors, identity or embeddings.embedding_identity(model_name), changed
    vectors: list = []
    identity: str | None = None
    changed = False
    for i in range(0, len(texts), _EMBED_BATCH):
        out, batch_identity = embeddings.encode_with_identity(
            texts[i : i + _EMBED_BATCH], model_name = model_name, normalize = True
        )
        changed = changed or (identity is not None and batch_identity != identity)
        identity = batch_identity
        vectors.extend(out)
        if on_progress is not None:
            on_progress(min(i + _EMBED_BATCH, len(texts)), len(texts))
    return vectors, identity, changed


def _embed_all(
    texts: list[str],
    model_name: str | None,
    on_progress: Callable[[int, int], None] | None = None,
):
    """A backend swap mid-document restarts the pass once, so one document stays in one vector space."""
    for _ in range(2):
        vectors, identity, changed = _embed_pass(texts, model_name, on_progress)
        if not changed:
            return vectors, identity
        logger.warning("embedder changed mid-document; re-embedding under the new one")
    return vectors, identity


def _scan_readers(ocr: bool | None, caption: bool | None) -> set[str]:
    """Captioning a scanned page also reads its text."""
    ocr_on = config.OCR_SCANNED if ocr is None else ocr
    caption_on = config.CAPTION_IMAGES if caption is None else caption
    readers = {"tesseract"} if ocr_on and pdf_ocr.local_ocr_configured() else set()
    if (ocr_on or caption_on) and captioner.vision_endpoint() is not None:
        readers |= {name for name, on in (("vision", ocr_on), ("caption", caption_on)) if on}
    return readers


def can_reread(
    doc: dict,
    ocr: bool | None = None,
    caption: bool | None = None,
) -> bool:
    unread = json.loads(doc.get("unread_pages") or "null")
    return bool(unread) and not _scan_readers(ocr, caption) <= set(unread.get("tried", ()))


def _ocr_scanned_pages(
    pages: list,
    stored_path: str,
    conn,
    job_id: str,
    ocr: bool | None = None,
    scope: str = "",
) -> tuple[list, set[int]]:
    if not (config.OCR_SCANNED if ocr is None else ocr):
        return pages, set()
    scanned = [
        p.page_number
        for p in pages
        if p.page_number is not None
        and (p.needs_ocr or len((p.text or "").strip()) < config.OCR_MIN_CHARS)
    ]
    if not scanned:
        return pages, set()
    required = {p.page_number for p in pages if p.needs_ocr}
    # Optional short/blank pages must not displace actual scans from the budget.
    scanned.sort(key = lambda number: number not in required)
    if len(scanned) > config.OCR_MAX_PAGES:
        logger.warning(
            "OCR: %d scanned pages exceed OCR_MAX_PAGES=%d; pages past the cap stay "
            "untranscribed (raise RAG_OCR_MAX_PAGES to cover them)",
            len(scanned),
            config.OCR_MAX_PAGES,
        )
    scanned = scanned[: config.OCR_MAX_PAGES]
    _progress(conn, job_id, "ocr", 0.25)
    texts = {}
    if captioner.vision_endpoint() is not None:
        with _vision_turns.turn(scope):
            page_pngs = parsers.render_pdf_pages(stored_path, scanned, dpi = config.OCR_DPI)
            texts = captioner.ocr_pages(
                page_pngs,
                on_progress = lambda done, total: _progress(
                    conn, job_id, "ocr", 0.25 + 0.15 * done / total
                ),
            )
    # Local OCR also covers scanned PDFs when only a text-only model is loaded.
    local_pages = [
        p.page_number
        for p in pages
        if p.needs_ocr and p.page_number in scanned and p.page_number not in texts
    ]
    texts.update(pdf_ocr.ocr_pages(stored_path, local_pages))
    if not texts:
        return pages, set()

    from .parsers import Page

    out: list = []
    ocred: set[int] = set()
    for page in pages:
        text = texts.get(page.page_number)
        if text:
            merged = merge_page_text((page.text or "").strip(), text)
            out.append(Page(text = merged, page_number = page.page_number, char_count = len(merged)))
            ocred.add(page.page_number)
        else:
            out.append(page)
    return out, ocred


def _replace_old_document(
    conn, replaces: tuple[str, str | None] | None, keep_path: str, document_id: str
) -> None:
    if replaces is None:
        return
    old_id, old_path = replaces
    try:
        conn.execute("BEGIN IMMEDIATE")
        if store.get_document(conn, document_id) is None:
            conn.rollback()
            return
        store.delete_document(conn, old_id)
        _remove_upload(old_path, keep_path = keep_path)
    except Exception:  # noqa: BLE001 - the new document is already live
        logger.warning("failed to remove replaced document %s", old_id, exc_info = True)


def _retire_orphan_after_failure(
    conn, replaces: tuple[str, str | None] | None, keep_path: str, document_id: str
) -> None:
    """Clears a never-indexed orphan after its replacement fails, else the scope stays indexing forever."""
    if replaces is None:
        return
    old_id, old_path = replaces
    try:
        conn.execute("BEGIN IMMEDIATE")
        doc = store.get_document(conn, old_id)
        if doc is None or doc.get("status") not in {"pending", "running"}:
            conn.rollback()
            return
        if store.get_document(conn, document_id) is None:
            conn.rollback()
            store.set_document_status(conn, old_id, "failed", error = "Indexing did not finish")
            return
        store.delete_document(conn, old_id)
        _remove_upload(old_path, keep_path = keep_path)
    except Exception:  # noqa: BLE001 - cleanup must not mask the original failure
        logger.warning("failed to retire orphaned document %s", old_id, exc_info = True)


class _ExpectedEmbed:
    def __init__(self, model_name: str | None) -> None:
        self._model_name = model_name
        _embed_queue.expect(model_name)
        self._pending = True

    def arrive(self) -> None:
        if self._pending:
            self._pending = False
            _embed_queue.unexpect(self._model_name)


class _StageSlot:
    """Held around parse and store but not the embed wait."""

    def __init__(self, slots: threading.Semaphore | None) -> None:
        self._slots = slots
        self._held = False

    def acquire(self) -> None:
        if self._slots is not None and not self._held:
            self._slots.acquire()
            self._held = True

    def release(self) -> None:
        if self._held:
            self._held = False
            self._slots.release()


def _finish_document(
    conn,
    job_id,
    scope,
    document_id,
    stored_path,
    chunks,
    vectors,
    regions,
    replaces,
    model_name = None,
) -> None:
    _progress(conn, job_id, "storing", 0.95)
    if _abort_if_document_deleted(conn, job_id, document_id):
        return
    try:
        store.add_chunks(conn, scope, document_id, chunks, vectors, regions, model_name = model_name)
    except Exception:
        if conn.in_transaction:
            conn.rollback()
        raise
    # add_chunks released the lock; re-check for a delete in that gap.
    if _abort_if_document_deleted(conn, job_id, document_id):
        return
    store.set_document_status(conn, document_id, "completed", num_chunks = len(chunks))
    _replace_old_document(conn, replaces, stored_path, document_id)

    _set_job(conn, job_id, status = "completed", stage = "done", progress = 1.0)
    row = conn.execute("SELECT unread_pages FROM documents WHERE id=?", (document_id,)).fetchone()
    _emit(
        job_id,
        {"type": "complete", "num_chunks": len(chunks), "unread_pages": store.unread_pages(row)},
    )


def media_chunks(items: list, count) -> list[chunking.Chunk]:
    return [
        chunking.Chunk(
            text = item.text,
            token_count = count(item.text),
            page_number = None,
            source_page_index = i,
            chunk_index = i,
            page_char_start = 0,
            page_char_end = len(item.text),
            kind = item.kind,
        )
        for i, item in enumerate(items)
    ]


def embed_media(
    images: list[bytes],
    model_name,
    on_progress = None,
):
    vectors: list = []
    identity = None
    step = max(1, config.EMBED_MEDIA_BATCH)
    for i in range(0, len(images), step):
        out, identity = embeddings.encode_media_with_identity(
            images[i : i + step], model_name = model_name
        )
        vectors.extend(out)
        if on_progress is not None:
            on_progress(min(i + step, len(images)), len(images))
    return vectors, identity


def _ingest_media(conn, job_id, scope, document_id, stored_path, model_name, replaces) -> None:
    row = conn.execute("SELECT filename FROM documents WHERE id=?", (document_id,)).fetchone()
    label = (row["filename"] if row else None) or os.path.basename(stored_path)
    endpoint = None
    if not embeddings.media_embedding_possible(model_name):
        endpoint = captioner.vision_endpoint()
        if endpoint is None:
            raise media.MediaEmbeddingUnsupported(
                captioner.out_of_tokens() or media.NO_MEDIA_PATH_MESSAGE
            )
    items = media.items(stored_path, label)
    _progress(conn, job_id, "embedding", 0.3)

    def progress(done, total):
        _progress(conn, job_id, "embedding", 0.3 + 0.6 * done / total)

    if endpoint is None:
        try:
            vectors, identity = embed_media([item.jpeg for item in items], model_name, progress)
        except media.MediaEmbeddingUnsupported as exc:
            endpoint = captioner.vision_endpoint()
            if endpoint is None:
                if str(exc) != media.UNSUPPORTED_MESSAGE:
                    raise
                raise media.MediaEmbeddingUnsupported(
                    captioner.out_of_tokens() or media.NO_MEDIA_PATH_MESSAGE
                ) from None
    if endpoint is not None:
        with _vision_turns.turn(scope):
            # The model can have been switched during the wait.
            endpoint = captioner.vision_endpoint() or endpoint
            described = [_described(item, endpoint) for item in items]
        # The description is the only content indexed here, so none at all fails the job for a retry.
        if items and described == [item.text for item in items]:
            raise RuntimeError(captioner.out_of_tokens() or media.DESCRIBE_FAILED_MESSAGE)
        items = [
            media.MediaItem(item.kind, text, item.jpeg) for item, text in zip(items, described)
        ]
        vectors, identity = _embed_all([item.text for item in items], model_name, progress)
    chunks = media_chunks(items, embeddings.token_counter(model_name))
    store.set_document_embedding_model(conn, document_id, identity)
    _finish_document(
        conn, job_id, scope, document_id, stored_path, chunks, vectors, None, replaces, model_name
    )


def _described(item, endpoint) -> str:
    sentence = captioner.describe_image(item.jpeg, endpoint)
    return f"{item.text}: {sentence}" if sentence else item.text


def _run(
    job_id: str,
    document_id: str,
    scope: str,
    stored_path: str,
    model_name: str | None,
    ocr: bool | None = None,
    caption: bool | None = None,
    replaces: tuple[str, str | None] | None = None,
    stage_slots: threading.Semaphore | None = None,
) -> None:
    conn = None
    slot = _StageSlot(stage_slots)
    expected = _ExpectedEmbed(model_name)
    held_model = captioner.hold_vision_model()
    try:
        slot.acquire()
        conn = rag_db.get_connection()
        # Hundreds of files share one write lock: on a busy disk, the default 5 s failed some.
        conn.execute("PRAGMA busy_timeout = 60000")
        _progress(conn, job_id, "parsing", 0.1)
        if media.is_media(stored_path):
            expected.arrive()
            _ingest_media(conn, job_id, scope, document_id, stored_path, model_name, replaces)
            return
        pages = parsers.parse(stored_path)
        is_pdf = stored_path.lower().endswith(".pdf")
        scanned_pages = {p.page_number for p in pages if p.needs_ocr}
        ocred: set[int] = set()
        caption_on = config.CAPTION_IMAGES if caption is None else caption
        ocr_on = config.OCR_SCANNED if ocr is None else ocr
        limit = config.OCR_MAX_PAGES if ocr_on else 0
        if is_pdf and 0 <= limit < len(scanned_pages):
            can_caption = caption_on and captioner.vision_endpoint() is not None
            # pages_with_figures checks the limit after appending the first page.
            caption_limit = max(1, config.CAPTION_MAX_PAGES) if can_caption else 0
            if ocr_on:
                _progress(conn, job_id, "ocr", 0.25)
            elif can_caption:
                _progress(conn, job_id, "captioning", 0.4)
            if 2 * (len(scanned_pages) - limit - caption_limit) > len(pages):
                covered = set(sorted(scanned_pages)[:limit])
                if can_caption:
                    try:
                        covered.update(
                            parsers.pages_with_figures(
                                stored_path, max_pages = caption_limit, exclude_pages = covered
                            )
                        )
                    except Exception:
                        logger.warning("figure selection failed for job %s", job_id, exc_info = True)
                if _abort_if_document_deleted(conn, job_id, document_id):
                    return
                if not job_leases.renew_owned(conn, job_leases.INGESTION, job_id):
                    conn.rollback()
                    raise job_leases.JobLeaseLost("Ingestion job lease was reclaimed")
                raise pdf_ocr.unreadable_pages_error(
                    scanned_pages - covered, captioner.out_of_tokens()
                )
            if _abort_if_document_deleted(conn, job_id, document_id):
                return
            conn.rollback()
        if is_pdf:
            pages, ocred = _ocr_scanned_pages(
                pages, stored_path, conn, job_id, ocr = ocr, scope = scope
            )
        if caption_on and is_pdf and captioner.vision_endpoint() is not None:
            _progress(conn, job_id, "captioning", 0.4)
            # Tiling keeps small labels and every sub-figure.
            try:
                fig_pages = parsers.pages_with_figures(
                    stored_path,
                    max_pages = config.CAPTION_MAX_PAGES,
                    # Skip only pages OCR actually transcribed; a scanned figure page past the OCR cap still tiles.
                    exclude_pages = ocred,
                )
                tiles = (
                    parsers.render_pdf_figure_tiles(
                        stored_path,
                        fig_pages,
                        dpi = config.FIGURE_DPI,
                        rows = config.FIGURE_TILE_ROWS,
                        cols = config.FIGURE_TILE_COLS,
                        overlap = config.FIGURE_TILE_OVERLAP,
                        fullpage = config.FIGURE_FULLPAGE,
                        max_tiles = config.CAPTION_MAX_IMAGES,
                    )
                    if fig_pages
                    else []
                )
            except Exception:
                logger.warning("figure tiling failed for job %s", job_id, exc_info = True)
                tiles = []
            if tiles:
                complete_captions: set[int] = set()
                captioned_tiles: dict[int, set[int]] = {}

                def record_caption(image):
                    number = image.page_number
                    if image.full_page:
                        complete_captions.add(number)
                    elif image.tile_index is not None and image.tile_count:
                        indices = captioned_tiles.setdefault(number, set())
                        indices.add(image.tile_index)
                        if len(indices) == image.tile_count:
                            complete_captions.add(number)

                with _vision_turns.turn(scope):
                    captions = captioner.caption_images(
                        tiles,
                        on_caption = record_caption,
                        on_progress = lambda done, total: _progress(
                            conn, job_id, "captioning", 0.4 + 0.2 * done / total
                        ),
                    )
                captions = captioner.merge_page_captions(captions)
                pages = captioner.splice_captions(pages, captions)
                ocred.update(complete_captions)

        unread = scanned_pages - ocred
        if 2 * len(unread) > len(pages):
            if _abort_if_document_deleted(conn, job_id, document_id):
                return
            if not job_leases.renew_owned(conn, job_leases.INGESTION, job_id):
                conn.rollback()
                raise job_leases.JobLeaseLost("Ingestion job lease was reclaimed")
            raise pdf_ocr.unreadable_pages_error(unread, captioner.out_of_tokens())
        store.set_document_unread_pages(
            conn,
            document_id,
            unread,
            tried = _scan_readers(ocr_on, caption_on) if unread else (),
        )

        _progress(conn, job_id, "chunking", 0.6)
        count = embeddings.token_counter(model_name)
        model_limit = embeddings.max_tokens(model_name)
        chunks = chunking.chunk_pages(
            pages,
            max_tokens = min(config.CHUNK_TOKENS, model_limit or config.CHUNK_TOKENS),
            overlap = config.CHUNK_OVERLAP,
            count = count,
            hard_token_limit = model_limit,
        )
        if not chunks:
            if _abort_if_document_deleted(conn, job_id, document_id):
                return
            if not job_leases.renew_owned(conn, job_leases.INGESTION, job_id):
                conn.rollback()
                raise job_leases.JobLeaseLost("Ingestion job lease was reclaimed")
            raise ValueError(
                "No extractable text found in file. Upload a document containing readable text."
            )

        _progress(conn, job_id, "embedding", 0.65)
        # An ST encode failure can swap to llama-server, so the embedder is known only once vectors exist.
        embedded_progress = 0.65

        def report_embeddings(done, total):
            nonlocal embedded_progress
            # Keep progress monotonic when a backend swap repeats a batch.
            embedded_progress = max(embedded_progress, 0.65 + 0.25 * done / total)
            _progress(conn, job_id, "embedding", embedded_progress)

        held_model.close()
        # Below a full batch, give the slot up so other documents can parse and join the batch.
        if len(chunks) < _EMBED_BATCH and embeddings.batches_across_documents(model_name):
            slot.release()
        expected.arrive()
        vectors, identity = _embed_all([c.text for c in chunks], model_name, report_embeddings)
        slot.acquire()
        store.set_document_embedding_model(conn, document_id, identity)

        regions = None
        if stored_path.lower().endswith(".pdf"):
            try:
                from . import locators
                regions = locators.pdf_regions_for_chunks(stored_path, pages, chunks)
            except Exception:
                logger.warning("pdf region location failed for job %s", job_id, exc_info = True)
                regions = None

        _finish_document(
            conn,
            job_id,
            scope,
            document_id,
            stored_path,
            chunks,
            vectors,
            regions,
            replaces,
            model_name,
        )
    except _IngestionCancelled:
        logger.info("ingestion job %s cancelled by unlink", job_id)
    except job_leases.JobLeaseLost:
        logger.info("ingestion job %s stopped after its lease was reclaimed", job_id)
    except Exception as exc:  # noqa: BLE001 - report any failure to the client
        logger.exception("ingestion job %s failed", job_id)
        try:
            if conn is None:
                conn = rag_db.get_connection()
            store.set_document_status(conn, document_id, "failed", error = str(exc))
            _set_job(conn, job_id, status = "failed", stage = "error", error = str(exc))
        except Exception:  # noqa: BLE001
            logger.exception("failed to record ingestion failure for job %s", job_id)
        _emit(job_id, {"type": "error", "stage": "error", "error": str(exc)})
    finally:
        held_model.close()
        expected.arrive()
        slot.release()
        if conn is not None:
            # Every exit but completion retires the orphan; nothing relaunches, so a lost lease ends the work.
            _retire_orphan_after_failure(conn, replaces, stored_path, document_id)
            conn.close()
        job_leases.release(job_leases.INGESTION, job_id)
        with _jobs_lock:
            _workers.pop(account_key(job_id), None)
        _emit(job_id, None)


def _run_upload(slots: threading.Semaphore, *args) -> None:
    with slots:
        _run(*args)


def start_ingestion(
    scope: str,
    kb_id: str | None,
    thread_id: str | None,
    filename: str,
    stored_path: str,
    *,
    project_id: str | None = None,
    model_name: str | None = None,
    ocr: bool | None = None,
    caption: bool | None = None,
    dedupe: bool = True,
    linked_folder_id: str | None = None,
    linked_relative_path: str | None = None,
    background: bool = True,
    content_hash: str | None = None,
    reuse_identical: bool = False,
    stage_slots: threading.Semaphore | None = None,
) -> tuple[str, str]:
    """A passed content_hash is trusted, never reverified; stage_slots bounds concurrent parse and store."""
    account_path(stored_path)
    if account_is_retired():
        raise RuntimeError("Account is retired")
    ext = os.path.splitext(stored_path)[1].lower()
    if ext not in config.UPLOAD_EXTS and ext not in config.MEDIA_SOURCE_EXTS:
        raise ValueError(f"unsupported file type: {ext}")

    _reap_finished_jobs()

    if content_hash is not None and not _SHA256_HEX_RE.match(content_hash):
        raise ValueError("content_hash must be a lowercase hex sha256 digest")
    sha = content_hash or _sha256_file(stored_path)
    reuse_identical = reuse_identical or (dedupe and "/" in filename)
    conn = rag_db.get_connection()
    try:
        # Resolve before BEGIN IMMEDIATE: it may run nvidia-smi or import torch, too slow to hold RESERVED.
        effective_model = model_name or config.effective_embedding_model()
        effective_identity = embeddings.embedding_identity(effective_model)
        # Prefetch before BEGIN IMMEDIATE: a cold read scans the vec0 partition and would starve other writers.
        prefetched = None
        if reuse_identical:
            candidate = store.reusable_document_by_hash(conn, scope, sha, ext, effective_identity)
            if candidate is not None and (
                not dedupe or store.document_by_hash(conn, scope, sha, filename) is None
            ):
                prefetched = (candidate["id"], store.prefetch_donor_vectors(conn, candidate))
        # Lease and document commit in one transaction, so cleanup never sees an unowned document.
        conn.execute("BEGIN IMMEDIATE")
        if conn.execute(
            "SELECT 1 FROM linked_folder_retired_scopes WHERE scope=?", (scope,)
        ).fetchone():
            conn.rollback()
            raise RuntimeError("Owning scope is being deleted")
        # Old doc deleted only after the replacement completes, so a failed re-index keeps it.
        replaces: tuple[str, str | None] | None = None
        existing = store.document_by_hash(conn, scope, sha, filename) if dedupe else None
        if existing is not None:
            doc = store.get_document(conn, existing)
            in_progress = doc.get("status") in {"pending", "running"}
            if in_progress:
                job = conn.execute(
                    "SELECT id FROM ingestion_jobs WHERE document_id=? "
                    "AND status IN ('pending','running') ORDER BY created_at DESC LIMIT 1",
                    (existing,),
                ).fetchone()
                if job is not None:
                    conn.commit()
                    _remove_upload(stored_path, keep_path = doc.get("stored_path"))
                    return existing, job["id"]
            empty_completed = (
                doc is not None and doc.get("status") == "completed" and not doc.get("num_chunks")
            )
            # Different embedder means stale vectors; NULL (legacy) counts as current.
            stale_model = (
                doc is not None
                and doc.get("status") == "completed"
                and not config.embedding_identity_matches(
                    doc.get("embedding_model"), effective_identity
                )
            )
            unread_scans = doc is not None and can_reread(doc, ocr, caption)
            if empty_completed or stale_model or in_progress or unread_scans:
                replaces = (existing, doc.get("stored_path"))
            else:
                job_id = _new_job(conn, existing, scope, status = "completed", progress = 1.0)
                _remove_upload(stored_path, keep_path = doc.get("stored_path"))
                with _jobs_lock:
                    _jobs[account_key(job_id)] = queue.Queue()
                _emit(
                    job_id,
                    {
                        "type": "complete",
                        "num_chunks": doc.get("num_chunks") or 0,
                        "unread_pages": store.unread_pages(doc),
                        "deduped": True,
                    },
                )
                _emit(job_id, None)
                return existing, job_id
        if dedupe:
            for failed in store.failed_documents_by_hash(conn, scope, sha, filename):
                store.delete_document(conn, failed["id"], commit = False)
                _remove_upload(failed.get("stored_path"), keep_path = stored_path)

        if reuse_identical and existing is None:
            donor = store.reusable_document_by_hash(conn, scope, sha, ext, effective_identity)
            if donor is not None and not can_reread(donor, ocr, caption):
                conn.execute("SAVEPOINT reuse_identical")
                reused_id = store.create_document(
                    conn,
                    scope = scope,
                    filename = filename,
                    sha256 = sha,
                    kb_id = kb_id,
                    thread_id = thread_id,
                    project_id = project_id,
                    status = "completed",
                    stored_path = stored_path,
                    embedding_model = donor["embedding_model"],
                    linked_folder_id = linked_folder_id,
                    linked_relative_path = linked_relative_path,
                    commit = False,
                )
                donor_chunks = donor["num_chunks"] or 0
                copied = store.copy_document_index(
                    conn,
                    donor,
                    reused_id,
                    scope,
                    prefetched[1] if prefetched and prefetched[0] == donor["id"] else None,
                )
                if rag_db.vec_table_exists(conn) and copied != donor_chunks:
                    # Donor lost vectors: ingest normally rather than copy a dense-search-invisible doc.
                    conn.execute("ROLLBACK TO reuse_identical")
                    conn.execute("RELEASE reuse_identical")
                    logger.info(
                        "folder reuse donor %s in scope %s is missing vectors; "
                        "falling back to a normal ingest",
                        donor["id"],
                        scope,
                    )
                else:
                    conn.execute("RELEASE reuse_identical")
                    conn.execute(
                        "UPDATE documents SET num_chunks=?, unread_pages=? WHERE id=?",
                        (donor_chunks, donor.get("unread_pages"), reused_id),
                    )
                    job_id = _new_job(conn, reused_id, scope, status = "completed", progress = 1.0)
                    with _jobs_lock:
                        _jobs[account_key(job_id)] = queue.Queue()
                    _emit(
                        job_id,
                        {"type": "complete", "num_chunks": donor_chunks, "reused": True},
                    )
                    _emit(job_id, None)
                    return reused_id, job_id

        document_id = store.create_document(
            conn,
            scope = scope,
            filename = filename,
            sha256 = sha,
            kb_id = kb_id,
            thread_id = thread_id,
            project_id = project_id,
            status = "pending",
            stored_path = stored_path,
            embedding_model = effective_identity,
            linked_folder_id = linked_folder_id,
            linked_relative_path = linked_relative_path,
            commit = False,
        )
        job_id = _new_job(conn, document_id, scope)
    finally:
        conn.close()

    try:
        job_leases.activate(job_leases.INGESTION, job_id)
        with _jobs_lock:
            _jobs[account_key(job_id)] = queue.Queue()
        args = (
            job_id,
            document_id,
            scope,
            stored_path,
            effective_model,
            ocr,
            caption,
            replaces,
            stage_slots,
        )
        if not background:
            _run(*args)
            return document_id, job_id
        with _jobs_lock:
            # An import has its own pool, so its documents cannot hold up the account's uploads.
            slots = _upload_slots.setdefault(
                stage_slots or account_key(scope), threading.Semaphore(_UPLOADS_IN_FLIGHT)
            )
        worker = account_thread(
            target = _run_upload,
            # Use effective_model, not model_name: a mid-job Settings change must not swap tokenizer or embedder.
            args = (slots, *args),
            daemon = True,
        )
        with _jobs_lock:
            _workers[account_key(job_id)] = worker
        worker.start()
    except Exception:
        with _jobs_lock:
            _workers.pop(account_key(job_id), None)
        job_leases.release(job_leases.INGESTION, job_id)
        fail_stalled_job(job_id, "Ingestion worker could not start")
        # _run never entered, so its finally cannot retire the orphan this retry replaced.
        conn = rag_db.get_connection()
        try:
            _retire_orphan_after_failure(conn, replaces, stored_path, document_id)
        finally:
            conn.close()
        raise
    return document_id, job_id


def job_worker_alive(job_id: str) -> bool:
    with _jobs_lock:
        worker = _workers.get(account_key(job_id))
    return worker is not None and worker.is_alive()


def fail_stalled_job(job_id: str, error: str) -> bool:
    if job_worker_alive(job_id):
        return False
    conn = rag_db.get_connection()
    try:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            "SELECT document_id, status FROM ingestion_jobs WHERE id=?", (job_id,)
        ).fetchone()
        if row is None or row["status"] in _TERMINAL_JOB_STATUSES:
            conn.rollback()
            return False
        conn.execute(
            "UPDATE documents SET status='failed', error=? "
            "WHERE id=? AND status IN ('pending','running')",
            (error, row["document_id"]),
        )
        conn.execute(
            "UPDATE ingestion_jobs SET status='failed', stage='error', error=? WHERE id=?",
            (error, job_id),
        )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
    _emit(job_id, {"type": "error", "stage": "error", "error": error})
    _emit(job_id, None)
    return True


def _new_job(
    conn,
    document_id: str,
    scope: str,
    *,
    status: str = "pending",
    progress: float = 0.0,
) -> str:
    import uuid
    from datetime import datetime, timezone

    job_id = str(uuid.uuid4())
    conn.execute(
        "INSERT INTO ingestion_jobs(id, document_id, scope, status, stage, progress, created_at) "
        "VALUES(?,?,?,?,?,?,?)",
        (
            job_id,
            document_id,
            scope,
            status,
            None,
            progress,
            datetime.now(timezone.utc).isoformat(),
        ),
    )
    if status not in _TERMINAL_JOB_STATUSES:
        if not job_leases.claim(conn, job_leases.INGESTION, job_id):
            raise RuntimeError("Could not claim ingestion job")
    conn.commit()
    return job_id


def _reap_finished_jobs() -> None:
    """Drops queues whose DB row is terminal, so pollers that never stream do not grow _jobs."""
    with _jobs_lock:
        job_ids = [
            key if isinstance(key, str) else key[1]
            for key in _jobs
            if (isinstance(key, str) and current_account().is_owner)
            or (isinstance(key, tuple) and key[0] == current_account().account_id)
        ]
    if not job_ids:
        return
    with closing(rag_db.get_connection()) as conn:
        finished = conn.execute(
            "SELECT id FROM ingestion_jobs WHERE id IN (SELECT value FROM json_each(?)) "
            "AND status IN ('completed','failed','cancelled')",
            (json.dumps(job_ids),),
        ).fetchall()
    with _jobs_lock:
        for (jid,) in finished:
            _jobs.pop(account_key(jid), None)


def delete_terminal_job(job_id: str) -> bool:
    conn = rag_db.get_connection()
    try:
        cursor = conn.execute(
            "DELETE FROM ingestion_jobs WHERE id=? AND status IN ('completed','failed','cancelled')",
            (job_id,),
        )
        conn.commit()
    finally:
        conn.close()
    if cursor.rowcount:
        with _jobs_lock:
            _jobs.pop(account_key(job_id), None)
        return True
    return False


def job_events(job_id: str):
    """Ends only on a terminal status, the None sentinel, or disconnect; idle time alone never ends it."""
    with _jobs_lock:
        q = _jobs.get(account_key(job_id))
    if q is None:
        return
    terminal = False
    try:
        while True:
            try:
                event = q.get(timeout = _SSE_POLL_SECONDS)
            except queue.Empty:
                try:
                    row = get_job_status(job_id)
                except Exception:  # noqa: BLE001
                    # Transient status read must not end the stream, or the UI drops a document whose worker still runs.
                    logger.warning(
                        "job_events status read failed for %s; continuing", job_id, exc_info = True
                    )
                    yield {"type": "heartbeat"}
                    continue
                if row is None or row.get("status") in _TERMINAL_JOB_STATUSES:
                    terminal = True
                    break
                yield {"type": "heartbeat"}
                continue
            if event is None:
                terminal = True
                break
            yield event
    finally:
        # Keep the queue while the worker runs so a disconnected client can resume.
        if not terminal:
            try:
                row = get_job_status(job_id)
                terminal = row is None or row.get("status") in _TERMINAL_JOB_STATUSES
            except Exception:  # noqa: BLE001
                # Cannot confirm terminality, so keep the queue rather than orphan a live worker's events.
                terminal = False
        if terminal:
            with _jobs_lock:
                _jobs.pop(account_key(job_id), None)


def get_job_status(job_id: str) -> dict | None:
    """Includes num_chunks: the poll path cannot get it from SSE."""
    conn = rag_db.get_connection()
    try:
        row = conn.execute(
            "SELECT j.*, d.num_chunks AS num_chunks, d.unread_pages FROM ingestion_jobs j "
            "LEFT JOIN documents d ON d.id = j.document_id WHERE j.id=?",
            (job_id,),
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def retire_account_ingestions() -> None:
    """Call before the roots move: a worker in a long parse only notices retirement at its next checkpoint."""
    with _jobs_lock:
        keys = [
            key
            for key in _workers
            if (isinstance(key, str) and current_account().is_owner)
            or (isinstance(key, tuple) and key[0] == current_account().account_id)
        ]
    for key in keys:
        job_leases.release(job_leases.INGESTION, key if isinstance(key, str) else key[1])
    stragglers = []
    for key in keys:
        with _jobs_lock:
            worker = _workers.get(key)
        if worker is None or worker is threading.current_thread():
            continue
        worker.join(timeout = _RETIRE_JOIN_SECONDS)
        if worker.is_alive():
            stragglers.append(key if isinstance(key, str) else key[1])
    if stragglers:
        raise RuntimeError(
            f"Retired account ingestion workers have not stopped: {sorted(stragglers)}"
        )
