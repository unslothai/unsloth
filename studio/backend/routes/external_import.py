# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Import other apps' conversations, or another Unsloth install's chats, from this machine's disk."""

import sqlite3
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from auth.authentication import get_current_subject
from auth.policy import OwnerOnly
from core.external_import import run_import, sources
from core.external_import import unsloth as unsloth_source
from loggers import get_logger
from utils.account_context import is_owner_context
from utils.utils import log_and_http_error

router = APIRouter()

logger = get_logger(__name__)

SourceKey = Literal["cursor", "claude", "codex", "opencode"]


class ExternalImportStatus(BaseModel):
    available: bool = False
    chats: int = 0


class ExternalImportResult(BaseModel):
    projects: int = 0
    chats: int = 0
    new_chats: int = 0
    messages: int = 0
    skipped: int = 0
    warnings: list[str] = []


class UnslothInstall(BaseModel):
    path: str
    chats: int


class UnslothImportRequest(BaseModel):
    path: str


# Declared before "/{source}" so the literal path wins.
@router.get("/unsloth/candidates", response_model = list[UnslothInstall])
def unsloth_import_candidates(current_subject: str = Depends(get_current_subject)):
    if not is_owner_context():
        return []
    found = []
    for home in unsloth_source.candidates():
        try:
            chats = unsloth_source.count_sessions(home)
        except (OSError, sqlite3.Error):
            continue
        found.append(UnslothInstall(path = str(home), chats = chats))
    return found


@router.post(
    "/unsloth",
    response_model = ExternalImportResult,
    dependencies = [Depends(get_current_subject), OwnerOnly],
)
def unsloth_import(body: UnslothImportRequest, current_subject: str = Depends(get_current_subject)):
    home = Path(body.path.strip()).expanduser()
    if not body.path.strip() or not home.is_absolute():
        raise HTTPException(
            status_code = 400, detail = "Enter the full path to an Unsloth folder."
        )
    try:
        summary = run_import(unsloth_source.SOURCE, home = home)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code = 400, detail = str(exc)) from exc
    except (OSError, sqlite3.DatabaseError) as exc:
        raise log_and_http_error(
            exc,
            500,
            "Could not read that Unsloth install's chats.",
            event = "external_import_failed",
            log = logger,
        ) from exc
    return ExternalImportResult(**vars(summary))


@router.get("/{source}/status", response_model = ExternalImportStatus)
def external_import_status(source: SourceKey, current_subject: str = Depends(get_current_subject)):
    # The host home is the owner's: a managed account never sees its histories.
    if not is_owner_context():
        return ExternalImportStatus()
    try:
        chats = sources()[source].session_count()
    except (OSError, sqlite3.Error) as exc:
        logger.warning("external_import_status_failed", source = source, error = str(exc))
        return ExternalImportStatus()
    return ExternalImportStatus(available = bool(chats), chats = chats)


# Authenticate first: until the bearer is resolved the request carries the default (owner) account.
@router.post(
    "/{source}",
    response_model = ExternalImportResult,
    dependencies = [Depends(get_current_subject), OwnerOnly],
)
def external_import(source: SourceKey, current_subject: str = Depends(get_current_subject)):
    try:
        summary = run_import(sources()[source])
    except OSError as exc:
        raise log_and_http_error(
            exc,
            500,
            f"Could not read {sources()[source].label}'s conversations.",
            event = "external_import_failed",
            log = logger,
        ) from exc
    return ExternalImportResult(**vars(summary))
