# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Native Memory V2: the /api/settings/memory/* routes and the capture workers' lifespan."""

import json
import re
from contextlib import asynccontextmanager, contextmanager
from typing import Literal, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, StrictStr

from auth.authentication import authenticated_via_api_key, get_current_subject
from loggers import get_logger
from utils.account_context import current_account

logger = get_logger(__name__)


@asynccontextmanager
async def _memory_workers(_app):
    # FastAPI merges this into the app's own lifespan through include_router, so main.py needs no hook.
    from core.memory import dreaming
    try:
        dreaming.resume_accounts()
    except Exception as exc:
        logger.warning("memory worker resume failed at startup: %s", exc)
    try:
        yield
    finally:
        try:
            dreaming.stop_all()
        except Exception as exc:
            logger.warning("memory workers failed to stop at shutdown: %s", exc)


router = APIRouter(lifespan = _memory_workers)


def _require_ui_session(via_api_key: bool = Depends(authenticated_via_api_key)) -> None:
    if via_api_key:
        raise HTTPException(status_code = 403, detail = "Managing memory requires a UI session.")


class MemoryRecordPatch(BaseModel):
    model_config = ConfigDict(extra = "forbid")
    id: Optional[str] = None
    scope: Literal["personal", "project"] = "personal"
    project_id: Optional[str] = None
    fact: Optional[StrictStr] = None
    key: Optional[StrictStr] = None
    category: Optional[StrictStr] = None
    pinned: Optional[StrictBool] = None
    importance: Optional[float] = Field(default = None, ge = 0.0, le = 1.0)
    confidence: Optional[float] = Field(default = None, ge = 0.0, le = 1.0)
    expires_at: Optional[StrictInt] = None
    revision: Optional[StrictInt] = None


class MemoryActionPatch(BaseModel):
    model_config = ConfigDict(extra = "forbid")
    action: Literal["pin", "unpin", "archive", "restore"]
    revision: Optional[StrictInt] = None


class MemoryClearPatch(BaseModel):
    model_config = ConfigDict(extra = "forbid")
    scope: Literal["personal", "project", "all"] = "personal"
    project_id: Optional[str] = None


class MemorySummaryPatch(BaseModel):
    model_config = ConfigDict(extra = "forbid")
    text: StrictStr
    scope: Literal["personal", "project"] = "personal"
    project_id: Optional[str] = None
    updated_at: Optional[StrictInt | str] = None


class MemorySettingsPatch(BaseModel):
    model_config = ConfigDict(extra = "forbid")
    enabled: Optional[StrictBool] = None
    auto_capture: Optional[StrictBool] = None
    dreaming: Optional[StrictBool] = None
    semantic: Optional[StrictBool] = None
    retrieval: Optional[StrictBool] = None
    profile: Optional[StrictStr] = None
    context_bytes: Optional[StrictInt] = Field(default = None, ge = 512, le = 65536)


def _memory_project_id(project_id: Optional[str]) -> Optional[str]:
    if not project_id:
        return None
    from storage import studio_db

    project = studio_db.get_chat_project(project_id)
    if not project or project.get("archived"):
        raise HTTPException(status_code = 404, detail = "Project is unavailable.")
    return project_id


def _memory_scopes(project_id: Optional[str]) -> list[tuple[str, Optional[str]]]:
    return [("personal", None)] + ([("project", project_id)] if project_id else [])


def _check_memory_account(expected_account: Optional[str]) -> None:
    if expected_account is not None and expected_account != current_account().account_id:
        raise HTTPException(status_code = 409, detail = "Account changed. Reload memory.")


def _memory_target(
    conn,
    *,
    thread_id: Optional[str],
    requested: Optional[str],
    binding_version: Optional[int] = None,
    expected_account: Optional[str] = None,
    write: bool = False,
) -> tuple[str, bool, int]:
    """The profile an operation reads or changes, from one connection snapshot.

    A thread binding wins. Otherwise the requested profile, else the active
    one. A change must name the profile the caller displayed (``requested``)
    and is refused when the binding moved since that read. Call inside the
    writer transaction for changes.
    """
    from core.memory import store

    binding = (
        conn.execute(
            "SELECT profile_id, can_write, updated_at FROM memory_bindings "
            "WHERE subject_type='thread' AND subject_id=?",
            (thread_id,),
        ).fetchone()
        if thread_id
        else None
    )
    if binding is not None:
        profile, can_write, version = binding[0], bool(binding[1]), int(binding[2])
    else:
        row = conn.execute(
            "SELECT value_json FROM app_settings WHERE key='memory_active_profile'"
        ).fetchone()
        active = json.loads(row[0]) if row else None
        profile = requested or (active if isinstance(active, str) and active else None)
        profile = profile or store.DEFAULT_PROFILE
        can_write, version = True, 0
    if write:
        _check_memory_account(expected_account)
        if not can_write:
            raise HTTPException(status_code = 403, detail = "This chat's memory profile is read-only.")
        if requested is None:
            raise HTTPException(status_code = 409, detail = "Reload memory before changing it.")
        if profile != requested or (binding_version is not None and binding_version != version):
            raise HTTPException(
                status_code = 409, detail = "The memory profile changed. Reload and try again."
            )
    return profile, can_write, version


def _memory_record_or_404(
    conn,
    record_id: str,
    *,
    profile: str,
    project_id: Optional[str] = None,
    revision: Optional[int],
) -> dict:
    from core.memory import store

    row = conn.execute("SELECT * FROM memory_records WHERE id=?", (record_id,)).fetchone()
    # A record id is account-global; it must not be mutated through a request
    # for another persona, or for a project other than the one shown.
    if (
        row is None
        or row["profile"] != profile
        or (row["scope"] == "project" and row["project_id"] != project_id)
    ):
        raise HTTPException(status_code = 404, detail = "Memory not found.")
    # Every change names the revision it was made against.
    if revision is None or int(row["revision"]) != int(revision):
        raise HTTPException(status_code = 409, detail = "Memory changed. Reload before editing it.")
    return store._row_to_record(row)


def open_memory():
    """The memory tables, or 409 with the reason when a newer Studio wrote them."""
    from core import chat_memory
    from core.memory import store

    try:
        return chat_memory._connection()
    except store.UnsupportedSchemaVersion as exc:
        raise HTTPException(status_code = 409, detail = str(exc)) from exc


@contextmanager
def _memory_writer():
    """One connection: schema set up and committed, then a writer transaction."""
    conn = open_memory()
    try:
        conn.execute("BEGIN IMMEDIATE")
        try:
            yield conn
            conn.commit()
        except ValueError as exc:
            conn.rollback()
            raise HTTPException(status_code = 409, detail = str(exc)) from exc
        except BaseException:
            conn.rollback()
            raise
    finally:
        conn.close()


@router.get("/memory/records")
def get_memory_records(
    project_id: Optional[str] = None,
    thread_id: Optional[str] = None,
    profile: Optional[str] = None,
    q: str = "",
    status: Optional[str] = "active",
    category: Optional[str] = None,
    include_archived: bool = False,
    limit: int = 100,
    offset: int = 0,
    current_subject: str = Depends(get_current_subject),
    _ui_session: None = Depends(_require_ui_session),
):
    from core.memory import dreaming, store

    project_id = _memory_project_id(project_id)
    conn = open_memory()
    try:
        # One read snapshot, so the records match the profile reported back.
        conn.execute("BEGIN")
        active_profile, can_write, binding_version = _memory_target(
            conn, thread_id = thread_id, requested = profile
        )
        scopes = _memory_scopes(project_id)
        records = store.list_records(
            conn,
            scopes = scopes,
            profile = active_profile,
            query = q,
            status = status if not include_archived else None,
            category = category,
            limit = limit,
            offset = offset,
            include_archived = include_archived,
        )
        summary = store.summary(
            conn,
            scope = "project" if project_id else "personal",
            project_id = project_id,
            profile = active_profile,
        )
        return dict(
            records = records,
            profile = active_profile,
            can_write = can_write,
            # JS numbers cannot represent nanosecond timestamps exactly.
            binding_version = str(binding_version),
            account_id = current_account().account_id,
            thread_id = thread_id,
            project_id = project_id,
            profiles = store.list_profiles(conn),
            summary = {**summary, "updated_at": str(summary["updated_at"])},
            conflicts = store.list_conflicts(conn, profile = active_profile, scopes = scopes),
            status = store.status(conn),
            maintenance = dict(
                last_dream_at = int(meta)
                if (meta := store._meta_get(conn, "last_dream_at"))
                else None,
                worker_running = dreaming.worker_running(),
            ),
            settings = store.settings(),
        )
    finally:
        conn.rollback()
        conn.close()


@router.put("/memory/records")
def put_memory_record(
    payload: MemoryRecordPatch,
    thread_id: Optional[str] = None,
    profile: Optional[str] = None,
    binding_version: Optional[int] = None,
    expected_account: Optional[str] = None,
    current_subject: str = Depends(get_current_subject),
    _ui_session: None = Depends(_require_ui_session),
):
    from core.memory import store

    project_id = _memory_project_id(payload.project_id)
    with _memory_writer() as conn:
        active_profile, _, _ = _memory_target(
            conn,
            thread_id = thread_id,
            requested = profile,
            binding_version = binding_version,
            expected_account = expected_account,
            write = True,
        )
        if payload.id:
            previous = _memory_record_or_404(
                conn,
                payload.id,
                profile = active_profile,
                project_id = project_id,
                revision = payload.revision,
            )
            patch = {
                key: value
                for key, value in dict(
                    fact = payload.fact,
                    key = payload.key,
                    category = payload.category,
                    pinned = payload.pinned,
                    importance = payload.importance,
                    confidence = payload.confidence,
                    expires_at = payload.expires_at,
                ).items()
                if value is not None
            }
            record = store.update_record(conn, payload.id, patch, revision = payload.revision)
            if previous["key"] != record["key"]:
                store.mirror_legacy_forget(conn, {**previous, "fact": None})
        else:
            if not payload.fact:
                raise ValueError("Provide a fact to remember.")
            record, _ = store.add(
                conn,
                scope = payload.scope,
                project_id = project_id,
                fact = payload.fact,
                key = payload.key,
                category = payload.category
                or ("preference" if payload.scope == "personal" else "project"),
                profile = active_profile,
                thread_id = thread_id,
                confidence = payload.confidence if payload.confidence is not None else 0.95,
                importance = payload.importance if payload.importance is not None else 0.7,
                pinned = bool(payload.pinned),
                expires_at = payload.expires_at,
                provenance = "user",
                allow_forgotten = True,
                actor = "user",
            )
        if not record["key"]:
            # The project page, worktree copies and unranked recall list facts by key.
            key = store.derive_key(record["fact"], record["category"], unique = True)
            record = store.update_record(conn, record["id"], {"key": key})
        # The legacy blob feeds the old settings view and the fallback path.
        store.mirror_legacy_record(conn, record)
    # Best effort and after commit: the fact is saved whether or not it embeds.
    store.semantic_store_committed(record)
    return record


@router.delete("/memory/records/{record_id}")
def delete_memory_record(
    record_id: str,
    thread_id: Optional[str] = None,
    profile: Optional[str] = None,
    binding_version: Optional[int] = None,
    expected_account: Optional[str] = None,
    project_id: Optional[str] = None,
    revision: Optional[int] = None,
    current_subject: str = Depends(get_current_subject),
    _ui_session: None = Depends(_require_ui_session),
):
    from core.memory import store
    with _memory_writer() as conn:
        active_profile, _, _ = _memory_target(
            conn,
            thread_id = thread_id,
            requested = profile,
            binding_version = binding_version,
            expected_account = expected_account,
            write = True,
        )
        _memory_record_or_404(
            conn, record_id, profile = active_profile, project_id = project_id, revision = revision
        )
        if not store.forget_record(conn, record_id, permanent = True, actor = "user"):
            raise HTTPException(status_code = 404, detail = "Memory not found.")
    return dict(deleted = True)


@router.post("/memory/clear")
def clear_memory_scope(
    payload: MemoryClearPatch,
    thread_id: Optional[str] = None,
    profile: Optional[str] = None,
    binding_version: Optional[int] = None,
    expected_account: Optional[str] = None,
    current_subject: str = Depends(get_current_subject),
    _ui_session: None = Depends(_require_ui_session),
):
    from core.memory import store

    project_id = _memory_project_id(payload.project_id)
    if payload.scope == "project" and not project_id:
        raise HTTPException(status_code = 400, detail = "Choose a project to clear.")
    with _memory_writer() as conn:
        active_profile, _, _ = _memory_target(
            conn,
            thread_id = thread_id,
            requested = profile,
            binding_version = binding_version,
            expected_account = expected_account,
            write = True,
        )
        if payload.scope == "all":
            # Every scope of this one profile in this account; other profiles
            # and user-edited summaries keep their own data.
            removed = store.clear_scope(conn, scope = "personal", profile = active_profile)
            projects = [row[0] for row in conn.execute("SELECT id FROM chat_projects")]
            for saved_project in projects:
                removed += store.clear_scope(
                    conn, scope = "project", project_id = saved_project, profile = active_profile
                )
        else:
            removed = store.clear_scope(
                conn,
                scope = payload.scope,
                project_id = project_id if payload.scope == "project" else None,
                profile = active_profile,
            )
    return dict(deleted = removed, profile = active_profile)


@router.post("/memory/records/{record_id}/action")
def memory_record_action(
    record_id: str,
    payload: MemoryActionPatch,
    thread_id: Optional[str] = None,
    profile: Optional[str] = None,
    binding_version: Optional[int] = None,
    expected_account: Optional[str] = None,
    project_id: Optional[str] = None,
    current_subject: str = Depends(get_current_subject),
    _ui_session: None = Depends(_require_ui_session),
):
    from core.memory import store
    with _memory_writer() as conn:
        active_profile, _, _ = _memory_target(
            conn,
            thread_id = thread_id,
            requested = profile,
            binding_version = binding_version,
            expected_account = expected_account,
            write = True,
        )
        _memory_record_or_404(
            conn,
            record_id,
            profile = active_profile,
            project_id = project_id,
            revision = payload.revision,
        )
        if payload.action in ("pin", "unpin"):
            record = store.set_pinned(conn, record_id, payload.action == "pin", actor = "user")
        elif payload.action == "archive":
            record = store.archive_record(conn, record_id, actor = "user")
        else:
            record = store.restore_record(conn, record_id, actor = "user")
        store.mirror_legacy_record(conn, record)
    return record


@router.get("/memory/summary")
def get_memory_summary(
    project_id: Optional[str] = None,
    profile: Optional[str] = None,
    thread_id: Optional[str] = None,
    current_subject: str = Depends(get_current_subject),
    _ui_session: None = Depends(_require_ui_session),
):
    from core.memory import store

    project_id = _memory_project_id(project_id)
    conn = open_memory()
    try:
        active_profile, _, _ = _memory_target(conn, thread_id = thread_id, requested = profile)
        return store.summary(
            conn,
            scope = "project" if project_id else "personal",
            project_id = project_id,
            profile = active_profile,
        )
    finally:
        conn.close()


@router.put("/memory/summary")
def put_memory_summary(
    payload: MemorySummaryPatch,
    profile: Optional[str] = None,
    thread_id: Optional[str] = None,
    binding_version: Optional[int] = None,
    expected_account: Optional[str] = None,
    current_subject: str = Depends(get_current_subject),
    _ui_session: None = Depends(_require_ui_session),
):
    from core.memory import store

    project_id = _memory_project_id(payload.project_id)
    if payload.updated_at is None or not re.fullmatch(r"[0-9]{1,19}", str(payload.updated_at)):
        raise HTTPException(status_code = 409, detail = "Reload the summary before editing it.")
    with _memory_writer() as conn:
        active_profile, _, _ = _memory_target(
            conn,
            thread_id = thread_id,
            requested = profile,
            binding_version = binding_version,
            expected_account = expected_account,
            write = True,
        )
        current = store.summary(
            conn, scope = payload.scope, project_id = project_id, profile = active_profile
        )
        if int(current["updated_at"]) != int(payload.updated_at):
            raise ValueError("The summary changed. Reload before editing it.")
        return store.set_summary(
            conn,
            scope = payload.scope,
            project_id = project_id,
            text = payload.text,
            profile = active_profile,
        )


@router.get("/memory/maintenance")
def get_memory_maintenance(
    current_subject: str = Depends(get_current_subject),
    _ui_session: None = Depends(_require_ui_session),
):
    from core.memory import dreaming
    open_memory().close()
    return dreaming.maintenance_status()


@router.post("/memory/maintenance/run")
def run_memory_maintenance(
    project_id: Optional[str] = None,
    thread_id: Optional[str] = None,
    profile: Optional[str] = None,
    binding_version: Optional[int] = None,
    expected_account: Optional[str] = None,
    current_subject: str = Depends(get_current_subject),
    _ui_session: None = Depends(_require_ui_session),
):
    """Clean the selected scopes now. A maintenance request, never chat capture."""
    from core.memory import dreaming

    project_id = _memory_project_id(project_id)
    conn = open_memory()
    try:
        active_profile, _, _ = _memory_target(
            conn,
            thread_id = thread_id,
            requested = profile,
            binding_version = binding_version,
            expected_account = expected_account,
            write = True,
        )
    finally:
        conn.close()
    return dreaming.run_once(
        scopes = dreaming.manual_scopes(active_profile, project_id), budget_seconds = 2.0
    )


@router.get("/memory/settings")
def get_memory_settings(
    current_subject: str = Depends(get_current_subject),
    _ui_session: None = Depends(_require_ui_session),
):
    from core.memory import dreaming, store
    open_memory().close()
    return dict(settings = store.settings(), status = dreaming.maintenance_status())


@router.put("/memory/settings")
def put_memory_settings(
    payload: MemorySettingsPatch,
    expected_account: Optional[str] = None,
    current_subject: str = Depends(get_current_subject),
    _ui_session: None = Depends(_require_ui_session),
):
    from core.memory import dreaming, store

    _check_memory_account(expected_account)
    saved = store.save_settings(payload.model_dump(exclude_none = True))
    # Committed: start, wake or stop this account's worker to match.
    dreaming.resume()
    return saved


@router.get("/memory/profiles")
def get_memory_profiles(
    current_subject: str = Depends(get_current_subject),
    _ui_session: None = Depends(_require_ui_session),
):
    from core.memory import store
    conn = open_memory()
    try:
        return dict(profiles = store.list_profiles(conn))
    finally:
        conn.close()


@router.put("/memory/profiles/{profile_id}")
def put_memory_profile(
    profile_id: str,
    name: str = "",
    shared: bool = False,
    expected_account: Optional[str] = None,
    current_subject: str = Depends(get_current_subject),
    _ui_session: None = Depends(_require_ui_session),
):
    from core.memory import store
    _check_memory_account(expected_account)
    with _memory_writer() as conn:
        return store.upsert_profile(conn, profile_id, name or profile_id, shared = shared)


@router.post("/memory/conflicts/{conflict_id}/resolve")
def resolve_memory_conflict(
    conflict_id: int,
    accept: bool = False,
    incumbent_revision: Optional[int] = None,
    project_id: Optional[str] = None,
    thread_id: Optional[str] = None,
    profile: Optional[str] = None,
    binding_version: Optional[int] = None,
    expected_account: Optional[str] = None,
    current_subject: str = Depends(get_current_subject),
    _ui_session: None = Depends(_require_ui_session),
):
    from core.memory import store

    project_id = _memory_project_id(project_id)
    with _memory_writer() as conn:
        active_profile, _, _ = _memory_target(
            conn,
            thread_id = thread_id,
            requested = profile,
            binding_version = binding_version,
            expected_account = expected_account,
            write = True,
        )
        resolved = store.resolve_conflict(
            conn,
            conflict_id,
            accept = accept,
            actor = "user",
            profile = active_profile,
            scopes = _memory_scopes(project_id),
            incumbent_revision = incumbent_revision,
        )
        if not resolved:
            raise HTTPException(status_code = 404, detail = "Conflict not found.")
    return dict(resolved = True)
