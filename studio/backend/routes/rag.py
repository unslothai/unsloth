# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Without sqlite-vec, KB list is an empty 200, others 503 except /extract-text; subject isn't a data tenant."""

from __future__ import annotations

from core.training.account_jobs import account_path
import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import sqlite3
import time
import unicodedata
import uuid
from contextlib import contextmanager
from typing import Annotated, Iterator, Literal

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import Field

from auth.authentication import (
    authenticated_via_api_key,
    get_current_subject,
    request_admitted_without_credential,
)
from core.rag import config, embeddings, folder_sync, ingestion, reembed, retrieval, store
from core.rag.page_text import merge_page_text
from storage import rag_db
from utils.account_context import (
    OWNER,
    AccountContext,
    bind_account,
    current_account,
    reset_account,
)
from utils.lazy_model import BaseModel
from utils.paths import ensure_dir, rag_uploads_root

logger = logging.getLogger(__name__)

router = APIRouter()


_UNAVAILABLE_DETAIL = "RAG is unavailable: the sqlite-vec extension could not be loaded."


def _require_rag() -> None:
    if not rag_db.rag_available():
        raise HTTPException(status_code = 503, detail = _UNAVAILABLE_DETAIL)


@contextmanager
def _rag_unavailable_as_503(cleanup_path: str | None = None) -> Iterator[None]:
    try:
        yield
    except rag_db.RagExtensionUnavailable as exc:
        _remove_stored_upload(cleanup_path)
        raise HTTPException(status_code = 503, detail = _UNAVAILABLE_DETAIL) from exc


def _rag_connection() -> sqlite3.Connection:
    with _rag_unavailable_as_503():
        return rag_db.get_connection()


def _availability(available: bool) -> dict:
    return {
        "ragAvailable": available,
        "ragUnavailableReason": None if available else _UNAVAILABLE_DETAIL,
    }


def _document_label(name: str) -> str:
    # A display label, never a path: the bytes are stored at uploads/<uuid><ext>.
    base = "".join(
        (" " if ch.isspace() else "")
        if unicodedata.category(ch) in ("Cc", "Cf", "Zl", "Zp")
        else ch
        for ch in name or ""
    )
    # Not \s+: U+3000 and the other Zs spaces belong to the name.
    base = re.sub(r" +", " ", base).strip() or "document"
    if len(base) <= 200:
        return base
    # Trim the stem: _save_upload gates on the extension.
    stem, ext = os.path.splitext(base)
    if not ext or len(ext) > 32:
        return base[:200]
    return stem[: 200 - len(ext)] + ext


_MAX_FOLDER_LABEL = 1024

# Kept narrow (splitting a real name loses part of it); multipart parsing unescapes "\\" to "\".
_LOOKS_LIKE_WINDOWS_PATH = re.compile(r"^(?:[A-Za-z]:[\\/]|\\\\?|\.{1,2}\\)")


def _sanitize_filename(name: str) -> str:
    # Not ntpath.basename ("P:L x.pdf" reads as a drive); classify before splitting on "/".
    raw = name or ""
    parts = re.split(r"[\\/]", raw) if _LOOKS_LIKE_WINDOWS_PATH.match(raw) else raw.split("/")
    return _document_label(parts[-1])


def _folder_label(relative_path: str | None, filename: str) -> str:
    parts = (_document_label(part) for part in (relative_path or "").split("/")[:-1] if part)
    label = "/".join([*(part for part in parts if part not in (".", "..")), filename])
    return label if len(label) <= _MAX_FOLDER_LABEL else filename


def _persist_upload_stream(
    source,
    filename: str,
    *,
    empty_detail: str,
    extra_exts: frozenset[str] = frozenset(),
) -> tuple[str, str, str]:
    ext = os.path.splitext(filename)[1].lower()
    if ext not in config.UPLOAD_EXTS and ext not in extra_exts:
        raise HTTPException(
            status_code = 400,
            detail = f"Unsupported file type '{ext}'. Allowed: {sorted(config.UPLOAD_EXTS)}",
        )
    uploads = ensure_dir(rag_uploads_root())
    stored_path = str(uploads / f"{uuid.uuid4().hex}{ext}")
    size = 0
    cap = config.MAX_UPLOAD_BYTES
    digest = hashlib.sha256()
    try:
        with open(stored_path, "wb") as out:
            while True:
                block = source.read(1 << 20)
                if not block:
                    break
                size += len(block)
                if cap and size > cap:
                    break
                out.write(block)
                digest.update(block)
    except OSError:
        _remove_stored_upload(stored_path)
        raise
    if cap and size > cap:
        _remove_stored_upload(stored_path)
        raise HTTPException(
            status_code = 413,
            detail = f"File exceeds the {cap // (1024 * 1024)} MB upload limit.",
        )
    if size == 0:
        _remove_stored_upload(stored_path)
        raise HTTPException(status_code = 400, detail = empty_detail)
    return stored_path, filename, digest.hexdigest()


def _save_upload(
    file: UploadFile, extra_exts: frozenset[str] = frozenset()
) -> tuple[str, str, str]:
    filename = _sanitize_filename(file.filename or "document")
    return _persist_upload_stream(
        file.file,
        filename,
        empty_detail = "Uploaded file is empty.",
        extra_exts = extra_exts,
    )


def _save_native_path_upload(
    lease: str, extra_exts: frozenset[str] = frozenset()
) -> tuple[str, str, str]:
    """The Rust-signed lease is re-verified before a single byte is read."""
    from utils.native_path_leases import NativePathLeaseError, verify_native_path_lease

    try:
        grant = verify_native_path_lease(
            lease,
            operation = "attach",
            expected_kind = "attachment",
            expected_path_type = "file",
            allowed_suffixes = sorted(config.UPLOAD_EXTS | extra_exts),
        )
    except NativePathLeaseError as exc:
        raise HTTPException(status_code = 400, detail = str(exc)) from exc

    account_path(grant.canonical_path)
    # Path.name is one component, so a "\" in it is part of the name, as in "AC\DC.pdf".
    filename = _document_label(grant.canonical_path.name)
    try:
        with open(grant.canonical_path, "rb") as source:
            return _persist_upload_stream(
                source,
                filename,
                empty_detail = "Dropped file is empty.",
                extra_exts = extra_exts,
            )
    except OSError as exc:
        raise HTTPException(status_code = 400, detail = "Dropped file could not be read.") from exc


def _resolve_document_upload(
    file: UploadFile | None,
    native_path_lease: str | None,
    extra_exts: frozenset[str] = frozenset(),
    relative_path: str | None = None,
) -> tuple[str, str, str]:
    if native_path_lease:
        return _save_native_path_upload(native_path_lease, extra_exts)
    if file is None:
        raise HTTPException(status_code = 400, detail = "No file was provided.")
    stored_path, filename, content_hash = _save_upload(file, extra_exts)
    return stored_path, _folder_label(relative_path, filename), content_hash


def _remove_stored_upload(stored_path: str | None) -> None:
    if not stored_path:
        return
    try:
        uploads = os.path.realpath(str(rag_uploads_root()))
        target = os.path.realpath(stored_path)
        if os.path.isfile(target) and os.path.commonpath([uploads, target]) == uploads:
            os.remove(target)
    except Exception:  # noqa: BLE001 - DB/index deletion has already succeeded.
        logger.warning("failed to remove RAG upload %s", stored_path, exc_info = True)


def _is_managed_preview_path(stored_path: str) -> bool:
    uploads = os.path.realpath(str(rag_uploads_root()))
    try:
        common = os.path.commonpath([uploads, os.path.realpath(stored_path)])
        return os.path.normcase(common) == os.path.normcase(uploads)
    except ValueError:
        return False


def _doc_view(row: dict) -> dict:
    return {
        "id": row["id"],
        "filename": row["filename"],
        "status": row["status"],
        "error": row.get("error"),
        "unreadPages": store.unread_pages(row),
        "numChunks": row.get("num_chunks") or 0,
        "kbId": row.get("kb_id"),
        "threadId": row.get("thread_id"),
        "projectId": row.get("project_id"),
        "linkedFolderId": row.get("linked_folder_id"),
        "managed": bool(row.get("linked_folder_id")),
        "createdAt": row.get("created_at"),
        **(
            {"job": {"stage": row["job_stage"], "progress": row["job_progress"]}}
            if "job_progress" in row
            else {}
        ),
    }


class CreateKbRequest(BaseModel):
    name: str = Field(min_length = 1, max_length = 200)
    description: str | None = None


class UpdateKbRequest(BaseModel):
    name: str | None = Field(default = None, max_length = 200)
    description: str | None = None


class SearchRequest(BaseModel):
    query: str
    kb_id: str | None = None
    thread_id: str | None = None
    project_id: str | None = None
    top_k: int = Field(default = config.TOP_K_HYBRID, ge = 1, le = 50)
    min_score: float = 0.0
    mode: str = "hybrid"


class LinkFolderRequest(BaseModel):
    name: str | None = Field(default = None, alias = "displayName", max_length = 200)
    auto_sync: bool = Field(default = True, alias = "autoSync")
    native_path_lease: str = Field(alias = "nativePathLease", min_length = 1)


class UpdateFolderRequest(BaseModel):
    name: str | None = Field(default = None, max_length = 200)
    auto_sync: bool | None = Field(default = None, alias = "autoSync")


class ServerLinkFolderRequest(BaseModel):
    server_folder_id: str = Field(alias = "serverFolderId", min_length = 1)
    name: str | None = Field(default = None, alias = "displayName", max_length = 200)
    auto_sync: bool = Field(default = True, alias = "autoSync")


def _require_server_folder_session(via_api_key: bool) -> None:
    if via_api_key or not current_account().is_owner:
        raise HTTPException(
            status_code = 403, detail = "Server source folders require an owner UI session"
        )


def _resolve_linked_folder_path(
    native_path_lease: str, *, verifier = None
) -> tuple[str, tuple[int, int]]:
    from utils.native_path_leases import NativePathLeaseError, verify_native_path_lease
    verify = verifier or verify_native_path_lease
    try:
        grant = verify(
            native_path_lease,
            operation = "link-documents",
            expected_kind = "document-folder",
            expected_path_type = "directory",
        )
        device_id = getattr(grant, "device_id", None)
        file_id = getattr(grant, "file_id", None)
        if device_id is None or file_id is None:
            raise NativePathLeaseError("Native folder grant has no stable identity.")
        return (
            folder_sync.validate_folder_path(str(grant.canonical_path)),
            (device_id, file_id),
        )
    except NativePathLeaseError as exc:
        raise HTTPException(status_code = 400, detail = str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code = 400, detail = str(exc)) from exc


def _folder_view(row: dict) -> dict:
    status = (
        "syncing"
        if row["status"] == "syncing"
        else "error"
        if row["status"] in {"error", "retired"}
        else "idle"
    )
    try:
        report = json.loads(row.get("scan_report") or "{}")
    except ValueError:
        report = {}
    if not isinstance(report, dict):
        report = {}
    return {
        "id": row["id"],
        "displayName": row["name"],
        "scopeType": row["scope_type"],
        "scopeId": row["scope_id"],
        "status": status,
        "error": row.get("last_error"),
        "lastSyncedAt": row.get("last_scan_at"),
        "lastChangedAt": row.get("last_change_at"),
        "skipped": report.get("skipped") or {},
        "failures": report.get("failures") or [],
        "failureCount": report.get("failureCount") or 0,
        "documentCount": row.get("file_count", 0),
        "activeJobId": row.get("active_job_id"),
        "scopeName": row.get("scope_name"),
        "createdAt": row["created_at"],
    }


def _scope_for_owner(scope_type: str, scope_id: str) -> str:
    return (
        store.kb_scope(scope_id)
        if scope_type == "knowledge_base"
        else store.project_scope(scope_id)
    )


def _require_scope_owner(
    scope_type: str,
    scope_id: str,
    conn: sqlite3.Connection | None = None,
) -> None:
    """Pass conn to reuse it, since sqlite-vec loads per connection."""
    if scope_type == "knowledge_base":
        if conn is not None:
            exists = store.get_kb(conn, scope_id) is not None
        else:
            owner_conn = _rag_connection()
            try:
                exists = store.get_kb(owner_conn, scope_id) is not None
            finally:
                owner_conn.close()
        detail = "Knowledge base not found"
    else:
        from storage.studio_db import get_chat_project
        exists = get_chat_project(scope_id) is not None
        detail = "Project not found"
    if not exists:
        raise HTTPException(status_code = 404, detail = detail)


def _require_document_owner(conn: sqlite3.Connection, document: dict) -> None:
    if document.get("kb_id") and store.get_kb(conn, document["kb_id"]) is None:
        raise HTTPException(status_code = 404, detail = "Document not found")
    if document.get("project_id"):
        from storage.studio_db import get_chat_project
        if get_chat_project(document["project_id"]) is None:
            raise HTTPException(status_code = 404, detail = "Document not found")


def _create_linked_folder(scope_type: str, scope_id: str, payload: LinkFolderRequest) -> dict:
    path, signed_identity = _resolve_linked_folder_path(payload.native_path_lease)
    return _create_linked_folder_at_path(scope_type, scope_id, payload, path, signed_identity)


def _create_linked_folder_at_path(
    scope_type: str,
    scope_id: str,
    payload: LinkFolderRequest | ServerLinkFolderRequest,
    path: str,
    expected_identity: tuple[int, int],
) -> dict:
    from utils.native_path_leases import redact_native_paths
    try:
        with folder_sync.scope_lock(_scope_for_owner(scope_type, scope_id)):
            _require_scope_owner(scope_type, scope_id)
            folder, job_id = folder_sync.create_folder_with_sync(
                scope_type = scope_type,
                scope_id = scope_id,
                path = path,
                expected_identity = expected_identity,
                name = payload.name,
                auto_sync = payload.auto_sync,
            )
        job = folder_sync.get_job(job_id)
        return {"linkedFolder": _folder_view(folder), "job": _folder_job_view(job)}
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code = 400, detail = str(exc)) from exc
    except Exception as exc:
        # An unhandled 500 lacks CORS headers, so desktop resent the POST with a spent grant (#13093).
        logger.exception("linked folder creation failed")
        raise HTTPException(
            status_code = 500,
            detail = f"Could not link the folder: {redact_native_paths(str(exc) or type(exc).__name__)}",
        ) from exc


@router.get("/knowledge-bases")
def list_knowledge_bases(subject: str = Depends(get_current_subject)) -> dict:
    try:
        conn = rag_db.get_connection()
    except rag_db.RagExtensionUnavailable:
        # Degrade only when vec0 is unavailable; locked or corrupt DBs must still raise.
        return {"knowledgeBases": [], **_availability(False)}
    try:
        kbs = store.list_kbs(conn)
        out = []
        for kb in kbs:
            docs = store.list_documents(conn, store.kb_scope(kb["id"]))
            out.append(
                {
                    "id": kb["id"],
                    "name": kb["name"],
                    "description": kb.get("description"),
                    "createdAt": kb.get("created_at"),
                    "documentCount": len(docs),
                    # A completed row without chunks is a legacy empty index the next upload redoes.
                    "indexedCount": sum(
                        1
                        for doc in docs
                        if doc.get("status") == "completed" and doc.get("num_chunks")
                    ),
                    "indexingCount": sum(
                        1 for doc in docs if doc.get("status") in ("pending", "running")
                    ),
                    "failedCount": sum(1 for doc in docs if doc.get("status") == "failed"),
                }
            )
        return {"knowledgeBases": out, **_availability(True)}
    finally:
        conn.close()


@router.post("/knowledge-bases")
def create_knowledge_base(
    payload: CreateKbRequest, subject: str = Depends(get_current_subject)
) -> dict:
    _require_rag()
    conn = _rag_connection()
    try:
        kb_id = store.create_kb(
            conn,
            name = payload.name.strip(),
            description = (payload.description or None),
            embedding_model = config.effective_embedding_model(),
        )
        return {"id": kb_id, "name": payload.name.strip()}
    finally:
        conn.close()


@router.patch("/knowledge-bases/{kb_id}")
def update_knowledge_base(
    kb_id: str,
    payload: UpdateKbRequest,
    subject: str = Depends(get_current_subject),
) -> dict:
    _require_rag()
    conn = _rag_connection()
    try:
        if store.get_kb(conn, kb_id) is None:
            raise HTTPException(status_code = 404, detail = "Knowledge base not found")
        sets, params = [], []
        if payload.name is not None:
            sets.append("name=?")
            params.append(payload.name.strip())
        if payload.description is not None:
            sets.append("description=?")
            params.append(payload.description or None)
        if sets:
            params.append(kb_id)
            conn.execute(f"UPDATE knowledge_bases SET {', '.join(sets)} WHERE id=?", params)
            conn.commit()
        return {"ok": True}
    finally:
        conn.close()


@router.delete("/knowledge-bases/{kb_id}")
def delete_knowledge_base(kb_id: str, subject: str = Depends(get_current_subject)) -> dict:
    _require_rag()
    with _rag_unavailable_as_503():
        deleted = folder_sync.retire_and_delete_kb(kb_id)
    if not deleted:
        raise HTTPException(status_code = 404, detail = "Knowledge base not found")
    try:
        folder_sync.delete_retired_scope(store.kb_scope(kb_id))
    except Exception:
        logger.warning("failed to delete retired knowledge-base scope %s", kb_id, exc_info = True)
    return {"ok": True}


def _raise_if_scope_retired(scope: str, detail: str = "Knowledge base is being deleted") -> None:
    if folder_sync.scope_retired(scope):
        raise HTTPException(status_code = 409, detail = detail)


# Upload routes stay sync so their blocking work runs in the threadpool.
@router.post("/knowledge-bases/{kb_id}/documents")
def upload_kb_document(
    kb_id: str,
    file: UploadFile | None = File(None),
    native_path_lease: str | None = Form(None, alias = "nativePathLease"),
    relative_path: str | None = Form(None, alias = "relativePath"),
    ocr: bool | None = Form(None),
    caption: bool | None = Form(None),
    subject: str = Depends(get_current_subject),
) -> dict:
    _require_rag()
    conn = _rag_connection()
    try:
        if store.get_kb(conn, kb_id) is None:
            raise HTTPException(status_code = 404, detail = "Knowledge base not found")
    finally:
        conn.close()
    scope = store.kb_scope(kb_id)
    _raise_if_scope_retired(scope)
    stored_path, filename, content_hash = _resolve_document_upload(
        file, native_path_lease, config.MEDIA_SOURCE_EXTS, relative_path
    )
    try:
        with folder_sync.scope_lock(scope):
            _require_scope_owner("knowledge_base", kb_id)
            _raise_if_scope_retired(scope)
            with _rag_unavailable_as_503(stored_path):
                document_id, job_id = ingestion.start_ingestion(
                    scope,
                    kb_id,
                    None,
                    filename,
                    stored_path,
                    ocr = ocr,
                    caption = caption,
                    content_hash = content_hash,
                )
    except Exception:
        _remove_stored_upload(stored_path)
        raise
    return {"documentId": document_id, "jobId": job_id, "filename": filename}


@router.get("/knowledge-bases/{kb_id}/documents")
def list_kb_documents(kb_id: str, subject: str = Depends(get_current_subject)) -> dict:
    _require_rag()
    conn = _rag_connection()
    try:
        docs = store.list_documents(conn, store.kb_scope(kb_id))
        return {"documents": [_doc_view(d) for d in docs]}
    finally:
        conn.close()


@router.post("/knowledge-bases/{kb_id}/linked-folders")
def link_kb_folder(
    kb_id: str,
    payload: LinkFolderRequest,
    subject: str = Depends(get_current_subject),
) -> dict:
    _require_rag()
    _require_scope_owner("knowledge_base", kb_id)
    return _create_linked_folder("knowledge_base", kb_id, payload)


# Stays sync for the reason above upload_kb_document.
@router.post("/threads/{thread_id}/documents")
def upload_thread_document(
    thread_id: str,
    file: UploadFile | None = File(None),
    native_path_lease: str | None = Form(None, alias = "nativePathLease"),
    relative_path: str | None = Form(None, alias = "relativePath"),
    ocr: bool | None = Form(None),
    caption: bool | None = Form(None),
    subject: str = Depends(get_current_subject),
) -> dict:
    _require_rag()
    from storage.studio_db import chat_thread_deleted

    if chat_thread_deleted(thread_id):
        raise HTTPException(status_code = 404, detail = "Chat not found")
    stored_path, filename, content_hash = _resolve_document_upload(
        file, native_path_lease, config.MEDIA_SOURCE_EXTS, relative_path
    )
    with _rag_unavailable_as_503(stored_path):
        document_id, job_id = ingestion.start_ingestion(
            store.thread_scope(thread_id),
            None,
            thread_id,
            filename,
            stored_path,
            ocr = ocr,
            caption = caption,
            content_hash = content_hash,
        )
    # The delete can commit after the check above.
    if chat_thread_deleted(thread_id):
        _discard_document(document_id)
        raise HTTPException(status_code = 404, detail = "Chat not found")
    return {"documentId": document_id, "jobId": job_id, "filename": filename}


@router.get("/threads/{thread_id}/documents")
def list_thread_documents(thread_id: str, subject: str = Depends(get_current_subject)) -> dict:
    _require_rag()
    conn = _rag_connection()
    try:
        docs = store.list_documents(conn, store.thread_scope(thread_id))
        return {"documents": [_doc_view(d) for d in docs]}
    finally:
        conn.close()


def _discard_document(document_id: str) -> None:
    conn = _rag_connection()
    try:
        document = store.get_document(conn, document_id) or {}
        store.delete_document(conn, document_id)
    finally:
        conn.close()
    # Best-effort: on Windows commonpath and os.remove can raise; must not 500.
    _remove_stored_upload(document.get("stored_path"))


# Stays sync for the reason above upload_kb_document.
@router.post("/projects/{project_id}/documents")
def upload_project_document(
    project_id: str,
    file: UploadFile | None = File(None),
    native_path_lease: str | None = Form(None, alias = "nativePathLease"),
    relative_path: str | None = Form(None, alias = "relativePath"),
    ocr: bool | None = Form(None),
    caption: bool | None = Form(None),
    subject: str = Depends(get_current_subject),
) -> dict:
    _require_rag()
    from storage.studio_db import get_chat_project

    if get_chat_project(project_id) is None:
        raise HTTPException(status_code = 404, detail = "Project not found")
    scope = store.project_scope(project_id)
    _raise_if_scope_retired(scope, "Project is being deleted")
    stored_path, filename, content_hash = _resolve_document_upload(
        file, native_path_lease, config.MEDIA_SOURCE_EXTS, relative_path
    )
    try:
        with folder_sync.scope_lock(scope):
            _require_scope_owner("project", project_id)
            _raise_if_scope_retired(scope, "Project is being deleted")
            with _rag_unavailable_as_503(stored_path):
                document_id, job_id = ingestion.start_ingestion(
                    scope,
                    None,
                    None,
                    filename,
                    stored_path,
                    project_id = project_id,
                    ocr = ocr,
                    caption = caption,
                    content_hash = content_hash,
                )
    except Exception:
        _remove_stored_upload(stored_path)
        raise
    # The threadpool project delete can commit after the check above.
    if get_chat_project(project_id) is None:
        _discard_document(document_id)
        raise HTTPException(status_code = 404, detail = "Project not found")
    return {"documentId": document_id, "jobId": job_id, "filename": filename}


@router.get("/projects/{project_id}/documents")
def list_project_documents(project_id: str, subject: str = Depends(get_current_subject)) -> dict:
    _require_rag()
    _require_scope_owner("project", project_id)
    conn = _rag_connection()
    try:
        docs = store.list_documents(conn, store.project_scope(project_id))
        return {"documents": [_doc_view(d) for d in docs]}
    finally:
        conn.close()


@router.post("/projects/{project_id}/linked-folders")
def link_project_folder(
    project_id: str,
    payload: LinkFolderRequest,
    subject: str = Depends(get_current_subject),
) -> dict:
    _require_rag()
    _require_scope_owner("project", project_id)
    return _create_linked_folder("project", project_id, payload)


@router.get("/server-source-folders")
def list_server_source_folders(
    subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
) -> dict:
    from core.rag import server_folders

    _require_server_folder_session(via_api_key)
    _require_rag()
    return {"folders": server_folders.available_folders()}


def _link_server_source_folder(
    scope_type: str, scope_id: str, payload: ServerLinkFolderRequest, via_api_key: bool
) -> dict:
    from core.rag import server_folders

    _require_server_folder_session(via_api_key)
    _require_rag()
    _require_scope_owner(scope_type, scope_id)
    try:
        path, identity = server_folders.resolve_folder(payload.server_folder_id)
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code = 400, detail = "Server source folder is unavailable") from exc
    if payload.name is None:
        payload = payload.model_copy(
            update = {"name": server_folders.display_name(payload.server_folder_id)}
        )
    return _create_linked_folder_at_path(scope_type, scope_id, payload, path, identity)


@router.post("/projects/{project_id}/server-linked-folders")
def link_server_project_folder(
    project_id: str,
    payload: ServerLinkFolderRequest,
    subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
) -> dict:
    return _link_server_source_folder("project", project_id, payload, via_api_key)


@router.post("/knowledge-bases/{kb_id}/server-linked-folders")
def link_server_kb_folder(
    kb_id: str,
    payload: ServerLinkFolderRequest,
    subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
) -> dict:
    return _link_server_source_folder("knowledge_base", kb_id, payload, via_api_key)


@router.get("/linked-folders")
def list_linked_folders(
    scope_type: str | None = Query(default = None),
    scope_id: str | None = Query(default = None),
    subject: str = Depends(get_current_subject),
) -> dict:
    _require_rag()
    if bool(scope_type) != bool(scope_id):
        raise HTTPException(
            status_code = 400, detail = "scope_type and scope_id must be provided together"
        )
    if scope_type:
        if scope_type not in {"knowledge_base", "project"}:
            raise HTTPException(status_code = 400, detail = "Unsupported linked-folder scope")
        scope = (
            store.kb_scope(scope_id)
            if scope_type == "knowledge_base"
            else store.project_scope(scope_id)
        )
        rows = folder_sync.list_folders(scope)
    else:
        conn = rag_db.get_connection()
        try:
            scopes = [
                row["scope"] for row in conn.execute("SELECT DISTINCT scope FROM linked_folders")
            ]
            kb_names = {row["id"]: row["name"] for row in store.list_kbs(conn)}
        finally:
            conn.close()
        from storage.studio_db import list_chat_projects

        project_names = {
            row["id"]: row["name"] for row in list_chat_projects(include_archived = True)
        }
        rows = [row for scope in scopes for row in folder_sync.list_folders(scope)]
        for row in rows:
            names = kb_names if row["scope_type"] == "knowledge_base" else project_names
            row["scope_name"] = names.get(row["scope_id"])
        rows = [row for row in rows if row["scope_name"] is not None]
    return {"linkedFolders": [_folder_view(row) for row in rows]}


@router.patch("/linked-folders/{folder_id}")
def update_linked_folder(
    folder_id: str,
    payload: UpdateFolderRequest,
    subject: str = Depends(get_current_subject),
) -> dict:
    _require_rag()
    try:
        row = folder_sync.update_folder(folder_id, name = payload.name, auto_sync = payload.auto_sync)
    except KeyError as exc:
        raise HTTPException(status_code = 404, detail = "Linked folder not found") from exc
    except ValueError as exc:
        raise HTTPException(status_code = 400, detail = str(exc)) from exc
    return {"linkedFolder": _folder_view(row)}


@router.delete("/linked-folders/{folder_id}")
def unlink_folder(
    folder_id: str,
    remove_index: bool = Query(default = True),
    subject: str = Depends(get_current_subject),
) -> dict:
    _require_rag()
    if not folder_sync.delete_folder(folder_id, remove_index = remove_index):
        raise HTTPException(status_code = 404, detail = "Linked folder not found")
    return {"ok": True}


@router.post("/linked-folders/{folder_id}/sync")
def sync_folder(folder_id: str, subject: str = Depends(get_current_subject)) -> dict:
    _require_rag()
    try:
        return {"job": _folder_job_view(folder_sync.get_job(folder_sync.request_sync(folder_id)))}
    except KeyError as exc:
        raise HTTPException(status_code = 404, detail = "Linked folder not found") from exc


@router.post("/linked-folders/{folder_id}/rebuild")
def rebuild_folder(folder_id: str, subject: str = Depends(get_current_subject)) -> dict:
    _require_rag()
    try:
        return {
            "job": _folder_job_view(
                folder_sync.get_job(folder_sync.request_sync(folder_id, rebuild = True))
            )
        }
    except KeyError as exc:
        raise HTTPException(status_code = 404, detail = "Linked folder not found") from exc


@router.get("/documents")
def list_all_uploaded_documents(subject: str = Depends(get_current_subject)) -> dict:
    """Every uploaded file across chats, projects, and knowledge bases (settings
    Data tab)."""
    _require_rag()
    conn = _rag_connection()
    try:
        docs = store.list_all_documents(conn)
        kb_names = {kb["id"]: kb["name"] for kb in store.list_kbs(conn)}
    finally:
        conn.close()

    from storage.studio_db import list_chat_projects

    project_names = {p["id"]: p["name"] for p in list_chat_projects(include_archived = True)}

    out = []
    for doc in docs:
        view = _doc_view(doc)
        stored_path = doc.get("stored_path")
        size = None
        if stored_path:
            try:
                size = os.path.getsize(stored_path)
            except OSError:
                size = None
        view["sizeBytes"] = size
        view["sha256"] = doc["sha256"]
        view["kbName"] = kb_names.get(doc.get("kb_id"))
        view["projectName"] = project_names.get(doc.get("project_id"))
        out.append(view)
    return {"documents": out}


def _deletable_document(conn: sqlite3.Connection, document_id: str) -> dict:
    doc = store.get_visible_document(conn, document_id)
    if doc is None:
        raise HTTPException(status_code = 404, detail = "Document not found")
    if doc.get("linked_folder_id"):
        raise HTTPException(
            status_code = 409,
            detail = "Linked-folder documents are managed by folder synchronization",
        )
    return doc


@router.delete("/documents/{document_id}")
def delete_document(document_id: str, subject: str = Depends(get_current_subject)) -> dict:
    _require_rag()
    conn = _rag_connection()
    try:
        doc = _deletable_document(conn, document_id)
        store.delete_document(conn, document_id)
        _remove_stored_upload(doc.get("stored_path"))
        return {"ok": True}
    finally:
        conn.close()


class DeleteDocumentsRequest(BaseModel):
    ids: list[str]
    project_id: str | None = None


# Other writers wait at most 5 s for the lock, so a large folder is committed in parts.
_DELETE_CHUNKS_PER_COMMIT = 10_000


@router.post("/documents/delete")
def delete_documents(
    payload: DeleteDocumentsRequest, subject: str = Depends(get_current_subject)
) -> dict:
    _require_rag()
    conn = _rag_connection()
    try:
        failed = []
        parts: list[list[dict]] = [[]]
        chunks = 0
        for document_id in dict.fromkeys(payload.ids):
            try:
                doc = _deletable_document(conn, document_id)
                if payload.project_id and doc["scope"] != store.project_scope(payload.project_id):
                    raise HTTPException(
                        status_code = 409, detail = "This file does not belong to the project"
                    )
            except HTTPException as exc:
                failed.append({"id": document_id, "status": exc.status_code, "detail": exc.detail})
                continue
            if chunks >= _DELETE_CHUNKS_PER_COMMIT:
                parts.append([])
                chunks = 0
            parts[-1].append(doc)
            chunks += doc["num_chunks"] or 0
        for docs in parts:
            store.delete_documents(conn, [doc["id"] for doc in docs])
            for doc in docs:
                _remove_stored_upload(doc.get("stored_path"))
        return {"failed": failed}
    finally:
        conn.close()


def _reembed_view(job: dict | None) -> dict | None:
    if job is None:
        return None
    return {
        "id": job["id"],
        "status": job["status"],
        "done": job["done"],
        "failed": job["failed"],
        "remaining": job["remaining"],
        "clippedChunks": job["clipped_chunks"],
        "progress": job["progress"],
        "error": job["error"],
    }


class ExplainSearchRequest(BaseModel):
    query: str = Field(min_length = 1, max_length = 4000)
    kb_id: str | None = None
    project_id: str | None = None
    top_k: int = Field(default = 10, ge = 1, le = 50)
    chat_top_k: int = Field(default = 5, ge = 1, le = 50)
    min_score: float = Field(default = 0.7, ge = 0.0, le = 1.0)
    mode: Literal["hybrid", "dense", "lexical"] = "hybrid"


def _owned_scopes(conn, kb_id: str | None, project_id: str | None) -> list[str]:
    if kb_id:
        _require_scope_owner("knowledge_base", kb_id, conn)
    if project_id:
        _require_scope_owner("project", project_id, conn)
    if not kb_id and not project_id:
        raise HTTPException(status_code = 400, detail = "Provide kb_id or project_id")
    return [
        *([store.kb_scope(kb_id)] if kb_id else []),
        *([store.project_scope(project_id)] if project_id else []),
    ]


@router.post("/search/explain")
def explain_search(
    payload: ExplainSearchRequest, subject: str = Depends(get_current_subject)
) -> dict:
    """Runs chat's automatic search for a question and says which passages chat would use."""
    from core.inference.tools import _autoinject_top_k
    from core.rag import tool

    _require_rag()
    conn = _rag_connection()
    try:
        _owned_scopes(conn, payload.kb_id, payload.project_id)
    finally:
        conn.close()
    try:
        return tool.explain_search(
            query = payload.query,
            top_k = payload.top_k,
            used_k = min(payload.chat_top_k, _autoinject_top_k()),
            min_dense_score = payload.min_score,
            scope_kb_id = payload.kb_id,
            scope_project_id = payload.project_id,
            mode = payload.mode,
        )
    except embeddings.EmbeddingModelDownloadRequiredError as exc:
        raise HTTPException(status_code = 409, detail = str(exc)) from exc


@router.get("/language-check")
def language_check(
    kb_id: str | None = Query(default = None),
    project_id: str | None = Query(default = None),
    subject: str = Depends(get_current_subject),
) -> dict:
    """Whether files here are in a language the current search model cannot tell apart."""
    from core.rag import language

    _require_rag()
    conn = _rag_connection()
    try:
        scopes = _owned_scopes(conn, kb_id, project_id)
        needed = language.needs_multilingual_model(conn, scopes)
    finally:
        conn.close()
    return {"needsMultilingualModel": needed, "suggestedModel": language.MULTILINGUAL_MODEL}


class RetryDocumentRequest(BaseModel):
    ocr: bool | None = None
    caption: bool | None = None


@router.post("/documents/{document_id}/retry")
def retry_document(
    document_id: str,
    payload: RetryDocumentRequest,
    subject: str = Depends(get_current_subject),
) -> dict:
    """Index a failed or partly read upload again from the copy Studio kept."""
    _require_rag()
    conn = _rag_connection()
    try:
        document = store.get_visible_document(conn, document_id)
        if document is None:
            raise HTTPException(status_code = 404, detail = "Document not found")
        _require_document_owner(conn, document)
    finally:
        conn.close()
    if document.get("linked_folder_id"):
        raise HTTPException(status_code = 409, detail = "This file is kept in sync by its folder")
    if document["status"] != "failed" and not ingestion.can_reread(
        document, payload.ocr, payload.caption
    ):
        raise HTTPException(
            status_code = 409,
            detail = "Nothing more can be read. Reading scanned pages needs a vision model loaded in "
            "Chat, or Tesseract OCR installed."
            if document.get("unread_pages")
            else "This file is already indexed",
        )
    stored_path = document.get("stored_path")
    if not stored_path or not os.path.isfile(stored_path):
        raise HTTPException(
            status_code = 410, detail = "The uploaded copy is gone. Upload the file again."
        )
    # Its own copy: a failed retry is listed beside the original, and removing either deletes its file.
    ext = os.path.splitext(document["filename"])[1].lower()
    with open(stored_path, "rb") as source:
        copy, filename, content_hash = _persist_upload_stream(
            source,
            document["filename"],
            empty_detail = "The uploaded copy is empty. Upload the file again.",
            extra_exts = frozenset({ext}),
        )
    with _rag_unavailable_as_503(copy):
        new_id, job_id = ingestion.start_ingestion(
            document["scope"],
            document.get("kb_id"),
            document.get("thread_id"),
            filename,
            copy,
            project_id = document.get("project_id"),
            ocr = payload.ocr,
            caption = payload.caption,
            content_hash = content_hash,
        )
    return {"documentId": new_id, "jobId": job_id, "filename": document["filename"]}


@router.get("/reembed")
def reembed_status(subject: str = Depends(get_current_subject)) -> dict:
    """Documents indexed under another embedder than the current one, and the re-embed job."""
    _require_rag()
    # Job first: one ending between the reads still says running, so the client polls for the counts.
    job = _reembed_view(reembed.status())
    with _rag_unavailable_as_503():
        stale = reembed.stale_counts()
    return {
        "staleDocuments": stale["documents"],
        "staleArchived": stale["archived"],
        "job": job,
    }


@router.post("/reembed")
def start_reembed(subject: str = Depends(get_current_subject)) -> dict:
    _require_rag()
    with _rag_unavailable_as_503():
        return {"job": _reembed_view(reembed.start())}


@router.post("/reembed/cancel")
def cancel_reembed(subject: str = Depends(get_current_subject)) -> dict:
    _require_rag()
    job = reembed.cancel()
    if job is None:
        raise HTTPException(status_code = 404, detail = "No re-embed job")
    return {"job": _reembed_view(job)}


@router.get("/jobs/{job_id}")
def job_status(job_id: str, subject: str = Depends(get_current_subject)) -> dict:
    _require_rag()
    with _rag_unavailable_as_503():
        row = ingestion.get_job_status(job_id)
    if row is None:
        raise HTTPException(status_code = 404, detail = "Job not found")
    return {
        "id": row["id"],
        "documentId": row["document_id"],
        "status": row["status"],
        "stage": row.get("stage"),
        "progress": row.get("progress") or 0.0,
        "error": row.get("error"),
        "unreadPages": store.unread_pages(row),
        "numChunks": row.get("num_chunks") or 0,
    }


# POST too: quick tunnels hold a streamed GET until it closes. The hidden GET keeps old clients.
@router.post("/jobs/{job_id}/events")
@router.get("/jobs/{job_id}/events", include_in_schema = False)
def job_events(job_id: str, subject: str = Depends(get_current_subject)) -> StreamingResponse:
    _require_rag()

    def gen():
        try:
            for event in ingestion.job_events(job_id):
                yield f"data: {json.dumps(event)}\n\n"
        except Exception as exc:  # noqa: BLE001
            yield f"data: {json.dumps({'type': 'error', 'error': str(exc)})}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        gen(),
        media_type = "text/event-stream",
        headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _folder_job_view(row: dict) -> dict:
    processed = (
        (row.get("added") or 0)
        + (row.get("changed") or 0)
        + (row.get("deleted") or 0)
        + (row.get("failed") or 0)
    )
    return {
        "id": row["id"],
        "linkedFolderId": row["folder_id"],
        "mode": row["kind"],
        "background": bool(row.get("periodic")),
        "status": row["status"],
        "stage": row.get("stage"),
        "progress": row.get("progress") or 0.0,
        "discoveredFiles": row.get("discovered") or 0,
        "processedFiles": processed,
        "indexedFiles": (row.get("added") or 0) + (row.get("changed") or 0),
        "removedFiles": row.get("deleted") or 0,
        "renamedFiles": row.get("renamed") or 0,
        "failedFiles": row.get("failed") or 0,
        # Folder-wide, out of discoveredFiles; processedFiles counts only this pass's changes.
        "syncedFiles": (row.get("up_to_date") or 0) + (row.get("checked") or 0),
        "error": row.get("error"),
        "createdAt": row.get("created_at"),
        "completedAt": row.get("completed_at"),
    }


@router.get("/linked-folder-jobs/{job_id}")
def folder_job_status(job_id: str, subject: str = Depends(get_current_subject)) -> dict:
    _require_rag()
    row = folder_sync.get_job(job_id)
    if row is None:
        raise HTTPException(status_code = 404, detail = "Folder sync job not found")
    return _folder_job_view(row)


# POST too, for the same reason as /jobs/{job_id}/events above.
@router.post("/linked-folder-jobs/{job_id}/events")
@router.get("/linked-folder-jobs/{job_id}/events", include_in_schema = False)
def folder_job_events(
    job_id: str, subject: str = Depends(get_current_subject)
) -> StreamingResponse:
    _require_rag()
    if folder_sync.get_job(job_id) is None:
        raise HTTPException(status_code = 404, detail = "Folder sync job not found")

    def gen():
        for event in folder_sync.job_events(job_id):
            if event is None:
                yield ": keepalive\n\n"
                continue
            view = _folder_job_view(event)
            view["type"] = (
                "complete"
                if event["status"] == "completed"
                else "error"
                if event["status"] == "failed"
                else "cancelled"
                if event["status"] == "cancelled"
                else "progress"
            )
            yield f"data: {json.dumps(view)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        gen(),
        media_type = "text/event-stream",
        headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# MAX_TEXT_ATTACHMENT_BYTES in text-attachment-accept.ts: the composer's ceiling for inline text.
_EXTRACT_TEXT_MAX_BYTES = 20 * 1024 * 1024


_IMAGE_TEXT_EXTS = frozenset(".png .jpg .jpeg .webp .gif .bmp .tif .tiff".split())
# A letter page at OCR_DPI, as PDF OCR sends.
_IMAGE_MAX_PIXELS = int(8.5 * 11 * config.OCR_DPI**2)
_IMAGE_DECODE_MAX_PIXELS = config.IMAGE_MAX_PIXELS


def _image_png(opened) -> bytes:
    """Never rescale by the file's DPI tag (PyMuPDF does, and cannot open WebP)."""
    import io

    from PIL import Image, ImageOps

    width, height = opened.size
    if width * height > _IMAGE_DECODE_MAX_PIXELS:
        raise ValueError(f"the image is too large ({width} x {height} pixels)")
    scale = min(1.0, (_IMAGE_MAX_PIXELS / (width * height)) ** 0.5)
    size = (max(1, int(width * scale)), max(1, int(height * scale)))
    opened.thumbnail(size, Image.Resampling.LANCZOS)
    rgba = ImageOps.exif_transpose(opened).convert("RGBA")
    # On white like PyMuPDF, or dark text on a transparent PNG turns black on black.
    image = Image.new("RGB", rgba.size, "white")
    image.paste(rgba, mask = rgba.getchannel("A"))
    out = io.BytesIO()
    # Tagged at OCR_DPI so Tesseract renders it 1:1.
    image.save(out, "PNG", dpi = (config.OCR_DPI, config.OCR_DPI))
    return out.getvalue()


def _image_text(
    path: str,
    filename: str,
    blocks: list | None = None,
) -> tuple[str, str | None]:
    """The loaded vision model reads each page, else local Tesseract; returns the text and any warning.
    ``blocks`` collects Tesseract's text blocks of a one-page image."""
    import tempfile

    from PIL import Image

    from core.rag import captioner, pdf_ocr

    pngs: dict[int, bytes] = {}
    failed: dict[int, Exception] = {}
    more = False
    # A handle: Pillow memory-maps a path's raw strips and scrambles rotated uncompressed TIFFs.
    with open(path, "rb") as upload, Image.open(upload) as opened:
        # TIFF frames are pages; GIF and WebP frames are animation.
        multipage = opened.format == "TIFF" and opened.is_animated
        if not multipage:
            pngs[1] = _image_png(opened)
        else:
            # Not n_frames: Pillow's page walk is quadratic, and a small TIFF can hold millions.
            for number in range(1, config.OCR_MAX_PAGES + 1):
                try:
                    opened.seek(number - 1)
                    pngs[number] = _image_png(opened)
                except EOFError:
                    break
                except Exception as exc:
                    # Pillow can still reach the pages after one it fails to set up.
                    failed[number] = exc
            else:
                more = True
                try:
                    opened.seek(config.OCR_MAX_PAGES)
                except EOFError:
                    more = False
                except Exception:
                    pass  # a page Pillow cannot set up is still a page
    if not pngs and failed:
        raise next(iter(failed.values()))
    texts = captioner.ocr_pages(pngs)
    if rest := sorted(pngs.keys() - texts.keys()):
        try:
            with tempfile.TemporaryDirectory() as tmp:
                normalized = os.path.join(tmp, "image.png")
                for number in rest:
                    with open(normalized, "wb") as handle:
                        handle.write(pngs[number])
                    if blocks is not None and not multipage:
                        text, found = pdf_ocr.ocr_image_blocks(normalized)
                        blocks.extend(found)
                    else:
                        text = pdf_ocr.ocr_pages(normalized, [1]).get(1, "")
                    if text:
                        texts[number] = text
        except OSError:
            # A full disk costs only the pages left for Tesseract.
            if not texts:
                raise
    text = "\n\n".join(texts[number] for number in sorted(texts))
    if not multipage:
        return text, None
    notes = []
    if failed:
        first, error = next(iter(failed.items()))
        cause = f"; page {first}: {error}" if len(failed) > 1 else f": {error}"
        notes.append(
            f"Could not read page{'s' if len(failed) > 1 else ''} {', '.join(map(str, failed))} "
            f"of {filename}{cause}."
        )
    unread = sorted(pngs.keys() - texts.keys())
    if unread:
        notes.append(_unread_pages_warning(filename, unread))
    if more:
        notes.append(f"Only the first {config.OCR_MAX_PAGES} pages of {filename} were read.")
    return text, " ".join(notes) or None


def _page_text(
    page,
    scanned_text: dict[int, str],
    *,
    raw: bool = False,
) -> str:
    # raw: leading whitespace is content (an empty TSV cell, a code block).
    original = page.text if raw else page.text.strip()
    return merge_page_text(original, scanned_text.get(page.page_number, ""))


def _length_before(pages: list, texts: dict[int, str], page_number: int) -> int:
    length = 0
    for page in pages:
        if page.page_number == page_number:
            break
        text = _page_text(page, texts)
        if text:
            length += len(text) + (2 if length else 0)
    return length


def _scanned_page_text(
    path: str,
    pages: list,
    max_chars: int | None = None,
) -> tuple[dict[int, str], list[int], int]:
    """Pages past max_chars are never OCR'd."""
    from core.rag import captioner, parsers, pdf_ocr

    scanned = [page.page_number for page in pages if page.needs_ocr]
    if not scanned:
        return {}, [], len(pages)
    wanted = scanned[: config.OCR_MAX_PAGES]
    texts: dict[int, str] = {}
    if max_chars is None:
        if captioner.vision_endpoint() is not None:
            texts = captioner.ocr_pages(parsers.render_pdf_pages(path, wanted, dpi = config.OCR_DPI))
        rest = [number for number in wanted if number not in texts]
        if rest:
            texts.update(pdf_ocr.ocr_pages(path, rest))
        return texts, [number for number in scanned if number not in texts], len(pages)

    # Counted in code points, never more than the page's UTF-16 units, so its cut still lands.
    def past_cap(number: int, extra: dict[int, str] | None = None) -> bool:
        return _length_before(pages, {**texts, **extra} if extra else texts, number) > max_chars

    if captioner.vision_endpoint() is not None:
        for number in wanted:
            if past_cap(number):
                break
            texts.update(
                captioner.ocr_pages(parsers.render_pdf_pages(path, [number], dpi = config.OCR_DPI))
            )
    rest = [number for number in wanted if number not in texts and not past_cap(number)]
    if rest:
        texts.update(pdf_ocr.ocr_pages(path, rest, until = past_cap))
    kept, length = len(pages), 0
    for index, page in enumerate(pages):
        if length > max_chars:
            kept = index
            break
        text = _page_text(page, texts)
        if text:
            length += len(text) + (2 if length else 0)
    kept_numbers = {page.page_number for page in pages[:kept]}
    return texts, [n for n in scanned if n in kept_numbers and n not in texts], kept


def _unread_pages_warning(filename: str, unread: list[int]) -> str:
    pages_label = ", ".join(map(str, unread[:20]))
    if len(unread) > 20:
        pages_label += f" and {len(unread) - 20} more"
    return (
        f"Could not read scanned page{'s' if len(unread) > 1 else ''} {pages_label} of "
        f"{filename}. Reading scanned pages needs a vision model loaded in Chat, or Tesseract OCR "
        f"installed, and covers at most {config.OCR_MAX_PAGES} pages."
    )


# Not gated on sqlite-vec: the composer inlines text of files it does not read in the browser.
@router.post("/extract-text")
def extract_text(
    file: UploadFile = File(...),
    # Translate keeps only the first max_chars; scanned pages past them are not OCR'd.
    max_chars: Annotated[int | None, Form(ge = 1)] = None,
    # Translate draws over an image Tesseract read; a vision model gives no boxes.
    boxes: Annotated[bool, Form()] = False,
    # Chat asks about pages by number; Translate must not get headings the document never had.
    page_numbers: Annotated[bool, Form()] = False,
    comments: Annotated[bool, Form()] = False,
    subject: str = Depends(get_current_subject),
) -> dict:
    from core.rag import parsers

    stored_path, filename, _digest = _save_upload(file, _IMAGE_TEXT_EXTS)
    if os.path.splitext(filename)[1].lower() in _IMAGE_TEXT_EXTS:
        blocks: list | None = [] if boxes else None
        try:
            text, warning = _image_text(stored_path, filename, blocks)
        except Exception as exc:
            raise HTTPException(
                status_code = 422, detail = f"{filename} could not be read: {exc}"
            ) from exc
        finally:
            _remove_stored_upload(stored_path)
        if not text.strip():
            raise HTTPException(
                status_code = 422,
                detail = warning
                or f"No text could be read from {filename}. Reading images needs a vision "
                "model loaded in Chat, or Tesseract OCR installed.",
            )
        result = {"filename": filename, "text": text, "truncated": False}
        if warning:
            result["warning"] = warning
        if blocks:
            result["blocks"] = blocks
        return result
    try:
        pages = (parsers.parse_for_chat if comments else parsers.parse)(stored_path)
        scanned_text, unread, kept = _scanned_page_text(stored_path, pages, max_chars)
    except ImportError as exc:
        raise HTTPException(status_code = 503, detail = f"{filename} could not be read: {exc}") from exc
    # Not only ValueError: python-docx raises its own errors for a damaged .docm/.dotx.
    except Exception as exc:
        raise HTTPException(status_code = 422, detail = f"{filename} could not be read: {exc}") from exc
    finally:
        _remove_stored_upload(stored_path)
    warning = _unread_pages_warning(filename, unread) if unread else None
    # Capped page by page: joining first would hold a huge extraction several times over.
    parts: list[bytes] = []
    room = _EXTRACT_TEXT_MAX_BYTES
    truncated = kept < len(pages)
    ext = os.path.splitext(filename)[1].lower()
    raw = ext in (".txt", ".md", ".markdown") or ext in config.SOURCE_TEXT_EXTS
    for page in pages[:kept]:
        chunk = _page_text(page, scanned_text, raw = raw).encode("utf-8")
        if not chunk:
            continue
        if page_numbers and ext == ".pdf":
            chunk = f"## Page {page.page_number}\n\n".encode() + chunk
        if parts:
            chunk = b"\n\n" + chunk
        if len(chunk) > room:
            parts.append(chunk[:room])
            truncated = True
            break
        parts.append(chunk)
        room -= len(chunk)
    text = b"".join(parts).decode("utf-8", errors = "ignore")
    # Refused only when unread scans were all there was; else the text loads with the warning.
    if warning and not text.strip():
        raise HTTPException(status_code = 422, detail = warning)
    result = {"filename": filename, "text": text, "truncated": truncated}
    if warning:
        result["warning"] = warning
        result["unread_pages"] = unread
    return result


@router.post("/search")
def search(payload: SearchRequest, subject: str = Depends(get_current_subject)) -> dict:
    _require_rag()
    conn = _rag_connection()
    try:
        if payload.kb_id:
            _require_scope_owner("knowledge_base", payload.kb_id, conn)
            scope = store.kb_scope(payload.kb_id)
        else:
            scopes = []
            if payload.project_id:
                _require_scope_owner("project", payload.project_id, conn)
                scopes.append(store.project_scope(payload.project_id))
            if payload.thread_id:
                scopes.append(store.thread_scope(payload.thread_id))
            if not scopes:
                raise HTTPException(
                    status_code = 400, detail = "Provide kb_id, project_id, or thread_id"
                )
            scope = scopes[0] if len(scopes) == 1 else scopes

        hits = retrieval.retrieve_documents(
            conn,
            scope,
            payload.query,
            k = payload.top_k,
            mode = payload.mode,
            min_score = payload.min_score,
        )
        hits = retrieval.filter_min_score(hits, payload.min_score)
        rows = store.chunks_by_id(conn, [h.chunk_id for h in hits])
        results = []
        for h in hits:
            r = rows.get(h.chunk_id)
            if r is None:
                continue
            results.append(
                {
                    "chunkId": h.chunk_id,
                    "documentId": r["document_id"],
                    "filename": r["filename"],
                    "page": r["page_number"],
                    "score": h.score,
                    "text": r["text"],
                }
            )
        return {"results": results}
    finally:
        conn.close()


# Per-process secret so pdf.js range requests work without a bearer header.
_PREVIEW_SECRET = secrets.token_bytes(32)
_PREVIEW_TTL = 600

_CONTENT_TYPES = {
    ".pdf": "application/pdf",
    ".txt": "text/plain; charset=utf-8",
    ".md": "text/markdown; charset=utf-8",
    ".markdown": "text/markdown; charset=utf-8",
    # Never text/html: uploaded HTML would run scripts same-origin.
    ".html": "text/plain; charset=utf-8",
    ".htm": "text/plain; charset=utf-8",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}


# The signed token carries the account it was minted for; empty means the owner.
_DOCUMENT_TOKEN_VERSION = "v2"


def _document_mac(document_id: str, exp: str, account_id: str) -> str:
    payload = f"rag:{_DOCUMENT_TOKEN_VERSION}:{account_id}:{document_id}.{exp}"
    return hmac.new(_PREVIEW_SECRET, payload.encode(), hashlib.sha256).hexdigest()


def _sign_document(document_id: str) -> str:
    account = current_account()
    account_id = "" if account.is_owner else account.account_id
    exp = str(int(time.time()) + _PREVIEW_TTL)
    return f"{exp}.{account_id}.{_document_mac(document_id, exp, account_id)}"


def _verify_document_token(document_id: str, token: str) -> AccountContext | None:
    try:
        exp_s, account_id, sig = token.split(".", 2)
    except ValueError:
        return None
    if "." in sig:
        return None
    if not hmac.compare_digest(sig, _document_mac(document_id, exp_s, account_id)):
        return None
    try:
        if int(exp_s) < int(time.time()):
            return None
    except ValueError:
        return None
    if not account_id:
        return OWNER
    from auth.storage import get_account_by_id

    account = get_account_by_id(account_id)
    return None if account is None or account.is_owner else account


@router.get("/documents/{document_id}/file-url")
def document_file_url(
    document_id: str,
    subject: str = Depends(get_current_subject),
    no_credential: Annotated[bool, Depends(request_admitted_without_credential)] = False,
) -> dict:
    """Mint a short-lived signed URL for the source file."""
    if no_credential:
        raise HTTPException(
            status_code = 403,
            detail = "Document links can only be created from the Unsloth UI or with an API key.",
        )
    _require_rag()
    conn = _rag_connection()
    try:
        doc = store.get_visible_document(conn, document_id)
        if doc is None or not doc.get("stored_path"):
            raise HTTPException(status_code = 404, detail = "Document file not available")
        _require_document_owner(conn, doc)
    finally:
        conn.close()
    token = _sign_document(document_id)
    return {"url": f"/api/rag/documents/{document_id}/file-signed?token={token}"}


@router.get("/documents/{document_id}/file-signed", response_model = None)
def document_file_signed(document_id: str, token: str = Query(...)) -> FileResponse:
    """Serve the source file gated by the HMAC token (no bearer) so pdf.js range
    requests work."""
    # Verify the token first: this endpoint has no bearer auth.
    account = _verify_document_token(document_id, token)
    if account is None:
        raise HTTPException(status_code = 401, detail = "Invalid or expired token")
    # No auth dependency on this route, so without this bind every read hits the owner's store.
    marker = bind_account(account)
    try:
        _require_rag()
        conn = _rag_connection()
        try:
            doc = store.get_visible_document(conn, document_id)
            if doc is not None:
                _require_document_owner(conn, doc)
        finally:
            conn.close()
        stored_path = (doc or {}).get("stored_path")
        if not doc or not stored_path or not os.path.isfile(stored_path):
            raise HTTPException(status_code = 404, detail = "Document file not found")
        if not _is_managed_preview_path(stored_path):
            raise HTTPException(status_code = 403, detail = "Forbidden")
    finally:
        reset_account(marker)
    ext = os.path.splitext(doc["filename"])[1].lower()
    return FileResponse(
        stored_path,
        media_type = _CONTENT_TYPES.get(ext, "application/octet-stream"),
        # linked documents have posix relative path names, invalid in this header
        filename = doc["filename"].rsplit("/", 1)[-1],
    )
