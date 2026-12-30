# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import subprocess
from typing import Any, Literal, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Response, UploadFile
from pydantic import ConfigDict, StrictBool, StrictStr

from auth.authentication import authenticated_via_api_key, get_current_subject
from core.inference.skill_links import (
    MAX_REPOSITORY_BYTES,
    download_skill_link,
    parse_skill_link,
)
from core.inference.skills import (
    MAX_SKILL_ARCHIVE_BYTES,
    SkillError,
    SkillExistsError,
    SkillNotFoundError,
    create_skill,
    delete_broken_skill,
    delete_skill,
    export_skill,
    import_skill_archive,
    folder_skills,
    list_skills,
    preview_skill_archive,
    project_skills,
    project_skills_scope,
    read_skill_manifest,
    read_skill_source,
    save_skill_source,
    set_all_skills_enabled,
    set_skill_enabled,
    skill_file,
    update_skill,
)
from hub.services.models import account_access
from utils.lazy_model import BaseModel


router = APIRouter()


class SkillRecord(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    name: str
    description: str
    source: Literal["project", "agents", "claude", "bundled"]
    enabled: bool
    valid: bool
    shadowed: bool
    linked: bool = False
    shadowed_by: Optional[Literal["project", "agents", "claude", "bundled"]] = None
    error: Optional[str] = None
    license: Optional[str] = None
    compatibility: Optional[str] = None
    metadata: Optional[dict[str, str]] = None
    allowed_tools: Optional[str] = None
    user_invocable: Optional[bool] = None
    disable_model_invocation: Optional[bool] = None
    path: Optional[str] = None


class SkillManifest(SkillRecord):
    instructions: str
    markdown: str


class SkillEnabledRequest(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    enabled: StrictBool


class AllSkillsEnabledRequest(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    # null restores the defaults a fresh install has.
    enabled: Optional[StrictBool]


class SkillDraft(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    description: StrictStr
    instructions: StrictStr


class SkillCreateRequest(SkillDraft):
    name: StrictStr


class SkillImportFailure(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    name: str
    error: str


class SkillPreview(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    name: str
    description: str
    files: int
    scripts: int
    exists: bool
    error: Optional[str] = None


class SkillImportResult(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    imported: list[SkillRecord] = []
    failed: list[SkillImportFailure] = []
    found: list[SkillPreview] = []


class SkillLinkRequest(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    url: StrictStr
    names: Optional[list[StrictStr]] = None
    replace: StrictBool = False
    preview: StrictBool = False


class SkillSource(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    name: str
    content: str
    path: str


class SkillSourceUpdate(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    content: StrictStr


def _require_ui_session(via_api_key: bool = Depends(authenticated_via_api_key)) -> None:
    if via_api_key:
        raise HTTPException(status_code = 403, detail = "Changing Agent Skills requires a UI session.")


def _invalidate_catalog() -> None:
    from routes.inference import _invalidate_agent_skills_cache
    _invalidate_agent_skills_cache()


def _http_error(exc: SkillError) -> HTTPException:
    if isinstance(exc, SkillNotFoundError):
        return HTTPException(status_code = 404, detail = str(exc))
    if isinstance(exc, SkillExistsError):
        return HTTPException(status_code = 409, detail = str(exc))
    return HTTPException(status_code = 400, detail = str(exc))


def _project(project_id: str) -> dict:
    from storage.studio_db import get_chat_project

    project = get_chat_project(project_id)
    if project is None:
        raise HTTPException(status_code = 404, detail = "Project not found.")
    return project


def _project_scope(project_id: Optional[str]):
    return project_skills_scope(project_skills(_project(project_id)) if project_id else None)


class FolderSkills(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    folder: Optional[str]
    skills: list[SkillRecord]


@router.get("/projects/{project_id}/folder", response_model = FolderSkills)
def get_project_folder_skills(
    project_id: str, current_subject: str = Depends(get_current_subject)
) -> dict[str, Any]:
    from storage.studio_db import available_project_working_folder
    folder = available_project_working_folder(_project(project_id))
    try:
        return {"folder": folder, "skills": folder_skills(folder) if folder else []}
    except SkillError as exc:
        raise _http_error(exc) from exc


@router.get("", response_model = list[SkillRecord])
def get_skills(
    project_id: Optional[str] = None, current_subject: str = Depends(get_current_subject)
) -> list[dict[str, Any]]:
    try:
        with _project_scope(project_id):
            records = list_skills()
    except SkillError as exc:
        raise HTTPException(status_code = 500, detail = "Could not read Agent Skills.") from exc
    # The client just saw the folders; the next inference scan must not serve an older snapshot.
    _invalidate_catalog()
    return records


@router.put("", response_model = list[SkillRecord])
def update_all_skills_enabled(
    payload: AllSkillsEnabledRequest,
    current_subject: str = Depends(get_current_subject),
    _ui_session: None = Depends(_require_ui_session),
) -> list[dict[str, Any]]:
    try:
        records = set_all_skills_enabled(payload.enabled)
    except SkillError as exc:
        raise _http_error(exc) from exc
    _invalidate_catalog()
    return records


@router.post("", response_model = SkillRecord, status_code = 201)
def create_skill_route(
    payload: SkillCreateRequest,
    current_subject: str = Depends(get_current_subject),
    _ui_session: None = Depends(_require_ui_session),
) -> dict[str, Any]:
    try:
        record = create_skill(payload.name, payload.description, payload.instructions)
    except SkillError as exc:
        raise _http_error(exc) from exc
    _invalidate_catalog()
    return record


def _import(data: bytes, *, names, replace: bool, preview: bool, **kwargs) -> dict[str, Any]:
    try:
        if preview:
            return {"found": preview_skill_archive(data, **kwargs)}
        result = import_skill_archive(data, names = names, replace = replace, **kwargs)
    except SkillError as exc:
        raise _http_error(exc) from exc
    _invalidate_catalog()
    return result


# 200, not 201: results can be partial.
@router.post("/import", response_model = SkillImportResult)
def import_skill_route(
    file: UploadFile = File(...),
    names: Optional[list[str]] = Form(None),
    replace: bool = Form(False),
    preview: bool = Form(False),
    current_subject: str = Depends(get_current_subject),
    _ui_session: None = Depends(_require_ui_session),
) -> dict[str, Any]:
    data = file.file.read(MAX_SKILL_ARCHIVE_BYTES + 1)
    if len(data) > MAX_SKILL_ARCHIVE_BYTES:
        raise HTTPException(status_code = 413, detail = "Skill archive exceeds the 20 MB limit.")
    return _import(data, names = names, replace = replace, preview = preview)


@router.post("/import/link", response_model = SkillImportResult)
def import_skill_link_route(
    payload: SkillLinkRequest,
    current_subject: str = Depends(get_current_subject),
    _ui_session: None = Depends(_require_ui_session),
) -> dict[str, Any]:
    try:
        link, data = download_skill_link(parse_skill_link(payload.url))
    except SkillError as exc:
        raise _http_error(exc) from exc
    return _import(
        data,
        names = payload.names,
        replace = payload.replace,
        preview = payload.preview,
        within = link.folder,
        limit = MAX_REPOSITORY_BYTES,
    )


@router.get("/{name}/source", response_model = SkillSource)
def get_skill_source(
    name: str, current_subject: str = Depends(get_current_subject)
) -> dict[str, Any]:
    try:
        return read_skill_source(name)
    except SkillError as exc:
        raise _http_error(exc) from exc


@router.put("/{name}/source", response_model = SkillRecord)
def update_skill_source(
    name: str,
    payload: SkillSourceUpdate,
    current_subject: str = Depends(get_current_subject),
    _ui_session: None = Depends(_require_ui_session),
) -> dict[str, Any]:
    try:
        record = save_skill_source(name, payload.content)
    except SkillError as exc:
        raise _http_error(exc) from exc
    _invalidate_catalog()
    return record


@router.get("/{name}", response_model = SkillManifest)
def get_skill(
    name: str,
    project_id: Optional[str] = None,
    current_subject: str = Depends(get_current_subject),
) -> dict[str, Any]:
    try:
        with _project_scope(project_id):
            return read_skill_manifest(name)
    except SkillError as exc:
        raise _http_error(exc) from exc


@router.get("/{name}/export", response_class = Response)
def export_skill_route(name: str, current_subject: str = Depends(get_current_subject)) -> Response:
    try:
        skill_name, archive = export_skill(name)
    except SkillError as exc:
        raise _http_error(exc) from exc
    return Response(
        content = archive,
        media_type = "application/zip",
        headers = {
            "Content-Disposition": f'attachment; filename="{skill_name}.zip"',
            "Cache-Control": "no-store",
        },
    )


def _show_skill_file(name: str, action: Literal["open", "reveal"]) -> Response:
    account_access.require_installation_owner()
    from routes.library import _reveal
    from utils.paths import path_utils
    from utils.paths.file_manager import file_manager_kind

    try:
        path, source = skill_file(name)
    except SkillError as exc:
        raise _http_error(exc) from exc
    if action == "reveal":
        _reveal(path)
        return Response(status_code = 204)
    if file_manager_kind() is None:
        raise HTTPException(status_code = 503, detail = "No desktop is available on this machine")
    try:
        if source == "bundled":
            # A copy: an edit would change Unsloth's own files, and an update would drop it.
            path_utils.open_in_default_app(path, path.parent)
        else:
            path_utils.launch_default_app(str(path))
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        raise HTTPException(status_code = 500, detail = "Could not open the file") from exc
    return Response(status_code = 204)


@router.post("/{name}/open", status_code = 204, response_class = Response)
def open_skill_file(
    name: str,
    current_subject: str = Depends(get_current_subject),
    _ui_session: None = Depends(_require_ui_session),
) -> Response:
    return _show_skill_file(name, "open")


@router.post("/{name}/reveal", status_code = 204, response_class = Response)
def reveal_skill_file(
    name: str,
    current_subject: str = Depends(get_current_subject),
    _ui_session: None = Depends(_require_ui_session),
) -> Response:
    return _show_skill_file(name, "reveal")


@router.put("/{name}", response_model = SkillRecord)
def update_skill_route(
    name: str,
    payload: SkillDraft,
    current_subject: str = Depends(get_current_subject),
    _ui_session: None = Depends(_require_ui_session),
) -> dict[str, Any]:
    try:
        record = update_skill(name, payload.description, payload.instructions)
    except SkillError as exc:
        raise _http_error(exc) from exc
    _invalidate_catalog()
    return record


@router.delete("/{name}", status_code = 204, response_class = Response)
def delete_skill_route(
    name: str,
    broken: bool = False,
    current_subject: str = Depends(get_current_subject),
    _ui_session: None = Depends(_require_ui_session),
) -> Response:
    try:
        (delete_broken_skill if broken else delete_skill)(name)
    except SkillError as exc:
        raise _http_error(exc) from exc
    _invalidate_catalog()
    return Response(status_code = 204)


@router.put("/{name}/enabled", response_model = SkillRecord)
def update_skill_enabled(
    name: str,
    payload: SkillEnabledRequest,
    project_id: Optional[str] = None,
    current_subject: str = Depends(get_current_subject),
    _ui_session: None = Depends(_require_ui_session),
) -> dict[str, Any]:
    try:
        if project_id:
            from storage.studio_db import update_chat_project

            with _project_scope(project_id):
                record = read_skill_manifest(name)
            update_chat_project(project_id, {"skillChoices": {record["name"]: payload.enabled}})
            updated = {key: record[key] for key in SkillRecord.model_fields if key in record}
            updated["enabled"] = payload.enabled
        else:
            updated = set_skill_enabled(name, payload.enabled)
        _invalidate_catalog()
        return updated
    except SkillNotFoundError as exc:
        raise HTTPException(status_code = 404, detail = str(exc)) from exc
    except SkillError as exc:
        raise HTTPException(status_code = 400, detail = str(exc)) from exc
