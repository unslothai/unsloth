# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Import other apps' conversations, or another Unsloth install's chats, from this machine's disk."""

import sqlite3
from pathlib import Path
from typing import Literal, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from auth.authentication import get_current_subject
from auth.policy import OwnerOnly
from core.external_import import llamacpp, setup, sources, sync
from core.external_import import unsloth as unsloth_source
from loggers import get_logger
from utils.account_context import is_owner_context, via_api_key_context
from utils.utils import log_and_http_error

router = APIRouter()

logger = get_logger(__name__)


async def _require_ui_session() -> None:
    if via_api_key_context():
        raise HTTPException(
            status_code = 403, detail = "Importing from other apps needs a Studio UI session."
        )


UiSessionOnly = Depends(_require_ui_session)

SourceKey = Literal[
    "cursor",
    "claude",
    "codex",
    "opencode",
    "dsh",
    "lmstudio",
    "ollama",
    "jan",
    "strata",
    "pi",
    "gemini",
    "hermes",
]


class ExternalImportStatus(BaseModel):
    available: bool = False
    chats: int = 0
    # Set when the app is here but its chats could not be read, which is not the same as having none.
    unreadable: Optional[bool] = None


class ExternalImportResult(BaseModel):
    projects: int = 0
    chats: int = 0
    new_chats: int = 0
    messages: int = 0
    skipped: int = 0
    warnings: list[str] = []
    instructions_added: bool = False
    mcp_servers_added: int = 0


class UnslothInstall(BaseModel):
    path: str
    chats: int


class UnslothImportRequest(BaseModel):
    path: str


class ImportRequest(BaseModel):
    # Project keys to leave out (and keep leaving out on sync); None keeps the stored selection.
    excluded: Optional[list[str]] = None
    chats: bool = True
    instructions: bool = False
    mcpServers: list[str] = []


class SetupInstructions(BaseModel):
    path: str
    chars: int
    imported: bool


class SetupMcpServer(BaseModel):
    name: str
    address: str
    local: bool
    added: bool


class SetupPreview(BaseModel):
    instructions: Optional[SetupInstructions] = None
    mcpServers: list[SetupMcpServer] = []


class SourceProjectPreview(BaseModel):
    key: str
    name: str
    chats: int


class ImportSourceState(BaseModel):
    lastImportedAt: Optional[int] = None
    excluded: list[str] = []
    path: Optional[str] = None


class ImportOverview(BaseModel):
    autoSync: bool = False
    intervalMinutes: int = sync.SYNC_INTERVAL_SECONDS // 60
    sources: dict[str, ImportSourceState] = {}


class ImportSettings(BaseModel):
    autoSync: bool


@router.get("/overview", response_model = ImportOverview)
def import_overview(current_subject: str = Depends(get_current_subject)):
    if not is_owner_context() or via_api_key_context():
        return ImportOverview()
    return ImportOverview(
        autoSync = sync.auto_sync_enabled(),
        sources = {key: ImportSourceState(**state) for key, state in sync.source_states().items()},
    )


@router.put(
    "/settings",
    response_model = ImportOverview,
    dependencies = [Depends(get_current_subject), OwnerOnly, UiSessionOnly],
)
def update_import_settings(
    body: ImportSettings, current_subject: str = Depends(get_current_subject)
):
    was_on = sync.auto_sync_enabled()
    sync.set_auto_sync(body.autoSync)
    if body.autoSync and not was_on:
        sync.start_sync_now()
    return import_overview(current_subject)


# Declared before "/{source}" so the literal path wins.
@router.get("/unsloth/candidates", response_model = list[UnslothInstall])
def unsloth_import_candidates(current_subject: str = Depends(get_current_subject)):
    if not is_owner_context() or via_api_key_context():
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
    dependencies = [Depends(get_current_subject), OwnerOnly, UiSessionOnly],
)
def unsloth_import(body: UnslothImportRequest, current_subject: str = Depends(get_current_subject)):
    home = Path(body.path.strip()).expanduser()
    if not body.path.strip() or not home.is_absolute():
        raise HTTPException(status_code = 400, detail = "Enter the full path to an Unsloth folder.")
    try:
        summary = sync.import_source("unsloth", home = home)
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


@router.get(
    "/llamacpp/status", response_model = ExternalImportStatus, response_model_exclude_none = True
)
def llamacpp_import_status(current_subject: str = Depends(get_current_subject)):
    return ExternalImportStatus(available = is_owner_context() and llamacpp.installed())


@router.get(
    "/{source}/status", response_model = ExternalImportStatus, response_model_exclude_none = True
)
def external_import_status(source: SourceKey, current_subject: str = Depends(get_current_subject)):
    # The host home is the owner's: a managed account never sees its histories.
    if not is_owner_context():
        return ExternalImportStatus()
    try:
        chats = sources()[source].session_count()
        available = bool(chats) or setup.has_setup(source)
    except (OSError, sqlite3.Error) as exc:
        logger.warning("external_import_status_failed", source = source, error = str(exc))
        return ExternalImportStatus(unreadable = True)
    return ExternalImportStatus(available = available, chats = chats)


@router.get(
    "/{source}/projects",
    response_model = list[SourceProjectPreview],
    dependencies = [Depends(get_current_subject), OwnerOnly, UiSessionOnly],
)
def external_import_projects(
    source: SourceKey, current_subject: str = Depends(get_current_subject)
):
    try:
        return sync.preview(source)
    except OSError as exc:
        raise log_and_http_error(
            exc,
            500,
            f"Could not read {sources()[source].label}'s conversations.",
            event = "external_import_preview_failed",
            log = logger,
        ) from exc


@router.put(
    "/{source}/selection",
    response_model = ImportSourceState,
    dependencies = [Depends(get_current_subject), OwnerOnly, UiSessionOnly],
)
def update_import_selection(
    source: SourceKey,
    body: ImportRequest,
    current_subject: str = Depends(get_current_subject),
):
    """What sync brings in from this source; takes effect on the next import."""
    sync.set_excluded(source, body.excluded or [])
    return ImportSourceState(**sync.source_states().get(source, {}))


@router.get(
    "/{source}/setup",
    response_model = SetupPreview,
    dependencies = [Depends(get_current_subject), OwnerOnly, UiSessionOnly],
)
def external_import_setup(source: SourceKey, current_subject: str = Depends(get_current_subject)):
    return SetupPreview(**setup.preview(source))


# Authenticate first: until the bearer is resolved the request carries the default (owner) account.
@router.post(
    "/{source}",
    response_model = ExternalImportResult,
    dependencies = [Depends(get_current_subject), OwnerOnly, UiSessionOnly],
)
def external_import(
    source: SourceKey,
    body: Optional[ImportRequest] = None,
    current_subject: str = Depends(get_current_subject),
):
    body = body or ImportRequest()
    result = ExternalImportResult()
    if body.chats:
        try:
            summary = sync.import_source(source, excluded = body.excluded)
        except OSError as exc:
            raise log_and_http_error(
                exc,
                500,
                f"Could not read {sources()[source].label}'s conversations.",
                event = "external_import_failed",
                log = logger,
            ) from exc
        result = ExternalImportResult(**vars(summary))
    if body.instructions or body.mcpServers:
        added, servers, warnings = setup.import_setup(
            source, instructions = body.instructions, mcp_servers = body.mcpServers
        )
        result.instructions_added = added
        result.mcp_servers_added = servers
        result.warnings = [*result.warnings, *warnings]
    return result
