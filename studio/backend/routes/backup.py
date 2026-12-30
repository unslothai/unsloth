# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


from contextlib import contextmanager
from typing import Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import ConfigDict, Field, StrictBool, StrictInt, StrictStr

from auth import policy
from auth.authentication import authenticated_via_api_key, get_current_subject
from core.backup import (
    BackupBusy,
    BackupCancelled,
    BackupError,
    BackupNotFound,
    jobs,
    restore,
)
from utils import backup_settings
from utils.lazy_model import BaseModel


def _require_ui_session(via_api_key: bool = Depends(authenticated_via_api_key)) -> None:
    if via_api_key:
        raise HTTPException(
            status_code = 403,
            detail = "Backups can only be managed from the Unsloth UI, not with an API key.",
        )


router = APIRouter(
    dependencies = [
        Depends(get_current_subject),
        Depends(policy.require_owner),
        Depends(_require_ui_session),
    ]
)


@contextmanager
def _backup_errors():
    try:
        yield
    except BackupNotFound as exc:
        raise HTTPException(status_code = 404, detail = str(exc))
    except BackupBusy as exc:
        raise HTTPException(status_code = 409, detail = str(exc))
    except BackupError as exc:
        raise HTTPException(status_code = 400, detail = str(exc))
    except BackupCancelled:
        raise HTTPException(status_code = 503, detail = "Unsloth is shutting down.")
    except OSError as exc:
        raise HTTPException(status_code = 500, detail = jobs.explain(exc))


class BackupSettingsResponse(BaseModel):
    enabled: bool
    interval_hours: int
    keep: int
    folder: str
    default_folder: str
    include_media: bool
    last_backup_at: Optional[str]
    last_error: Optional[str]
    next_backup_at: Optional[str]


class BackupSettingsUpdate(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    enabled: StrictBool = False
    interval_hours: StrictInt = 24
    keep: StrictInt = 7
    folder: Optional[StrictStr] = Field(default = None, max_length = 4096)
    include_media: StrictBool = False


class BackupItem(BaseModel):
    name: str
    size_bytes: int
    created_at: str
    automatic: bool
    app_version: Optional[str]
    includes_media: bool
    restorable: bool
    problem: Optional[str]


class LastRestore(BaseModel):
    name: Optional[str]
    finished_at: str
    ok: bool
    error: Optional[str]
    warning: Optional[str] = None
    previous_data: Optional[str]


class BackupListResponse(BaseModel):
    backups: list[BackupItem]
    folder_error: Optional[str] = None
    pending_restore: Optional[str]
    last_restore: Optional[LastRestore]


class BackupStatusResponse(BaseModel):
    state: Literal["idle", "backing_up", "checking", "error"]
    progress: Optional[float]
    error: Optional[str]


class BackupStartedResponse(BaseModel):
    started: bool


class RestoreResponse(BaseModel):
    restart_required: bool


@router.get("/settings", response_model = BackupSettingsResponse)
def get_backup_settings():
    return backup_settings.public(backup_settings.load())


@router.put("/settings", response_model = BackupSettingsResponse)
def put_backup_settings(payload: BackupSettingsUpdate):
    with _backup_errors():
        return backup_settings.public(backup_settings.save(payload.model_dump(exclude_unset = True)))


@router.get("/status", response_model = BackupStatusResponse)
def get_backup_status():
    return jobs.status()


@router.get("", response_model = BackupListResponse, response_model_exclude_unset = True)
def list_backups():
    with _backup_errors():
        result = {
            "pending_restore": restore.pending_restore(),
            "last_restore": restore.last_restore(),
        }
        try:
            result["backups"] = jobs.list_backups()
        except (BackupError, OSError) as exc:
            result.update(backups = [], folder_error = jobs.explain(exc))
        return result


@router.post("", response_model = BackupStartedResponse, status_code = 202)
def start_backup():
    with _backup_errors():
        jobs.start_backup()
    return {"started": True}


@router.delete("/pending-restore", status_code = 204)
def cancel_pending_restore():
    with _backup_errors():
        jobs.cancel_restore()
    return Response(status_code = 204)


@router.delete("/{name}", status_code = 204)
def delete_backup(name: str):
    with _backup_errors():
        jobs.delete_backup(name)
    return Response(status_code = 204)


@router.post("/{name}/restore", response_model = RestoreResponse)
def restore_backup(name: str):
    with _backup_errors():
        jobs.stage_restore(name)
    return {"restart_required": True}
