# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import contextlib
import json
import os
import re
import sqlite3
import threading
import unicodedata
from functools import partial
from typing import Annotated, Any, Iterator, Literal, Optional, Union
from urllib.parse import quote

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, Response, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.routing import APIRoute
from fastapi.responses import StreamingResponse
from pydantic import (
    AfterValidator,
    BeforeValidator,
    ConfigDict,
    Field,
    StringConstraints,
    TypeAdapter,
    ValidationError,
    field_serializer,
    field_validator,
    model_validator,
)

from auth.authentication import get_current_subject
from core import chat_display, chat_originals
from core.inference import temporary_media
from auth import policy
from routes.project_git import router as project_git_router
from routes.sidebar_sections import router as sidebar_sections_router
from routes.chat_generation_runs import cancel_account_run
from core.inference.llama_server_args import (
    BATCH_MAX,
    BATCH_MIN,
    CACHE_RAM_MAX_MIB,
    CTX_CHECKPOINTS_MAX,
    PARALLEL_MAX,
    PARALLEL_MIN,
)
from loggers import get_logger
from utils.lazy_model import BaseModel
from utils.reasoning_budget import validate_reasoning_budget_message
from utils.api_errors import safe_validation_errors
from utils.account_context import current_account_id, is_owner_context, via_api_key_context
from utils.paths.project_folder_identity import project_working_folder_stable_identity
from utils.utils import safe_curated_detail, log_and_http_error
from storage.studio_db import (
    StoredJson,
    ChatForkActiveGenerationError,
    MAX_PINNED_CHAT_IDS,
    MAX_PINNED_CHAT_ID_LENGTH,
    ChatMessageConflictError,
    ChatMessageProtectedError,
    ChatMessagesMissingError,
    ChatNotArchivedError,
    ChatThreadDeletedError,
    ChatThreadPreconditionFailed,
    CorruptSettingsError,
    ProjectWorkspaceError,
    ProjectWorkspaceNotCreatedError,
    ProjectWorkspaceUnavailableError,
    build_chat_history_export,
    chat_attachment_files,
    chat_message_thread_id,
    clear_chat_history,
    clear_chat_history_with_replay_status,
    mark_clear_operation_caches_cleared,
    one_reference_scan,
    record_clear_operation_reap_scope,
    reclaim_free_space,
    unreaped_clear_operation_image_ids,
    count_chat_threads,
    count_forks_for_message,
    delete_chat_attachment,
    delete_chat_project,
    delete_chat_threads_with_active_runs,
    ensure_chat_project_workspace,
    find_chat_project_by_working_folder,
    find_terms_in_chats,
    fork_chat_thread,
    fork_counts_for_thread,
    get_chat_attachment,
    get_chat_project,
    chat_revision_probe,
    chat_revision_source,
    chat_revision_span,
    chat_settings_in_conn,
    chat_thread_has_messages,
    chat_turn_had_another_reply,
    get_chat_history_revisions,
    get_chat_thread,
    get_chat_pins,
    get_chat_message,
    next_message_created_at,
    list_changed_chat_messages_for_threads,
    list_chat_attachments_page,
    list_chat_projects,
    list_chat_sidebar_rows,
    lookup_chat_sidebar_row_ids,
    SidebarCursorError,
    SIDEBAR_ROWS_MAX_LIMIT,
    list_chat_legacy_imports,
    list_chat_settings,
    list_chat_messages,
    list_chat_message_changes,
    list_chat_messages_page,
    list_chat_messages_changed,
    list_chat_messages_for_threads,
    count_chat_messages_for_threads,
    list_chat_threads,
    remap_chat_thread_document_ids,
    set_chat_project_working_folder,
    project_working_folder_status,
    ProjectWorkingFolderConflictError,
    migrate_chat_pins,
    PRESET_EDITED_KEYS,
    sync_chat_messages,
    thread_system_project,
    update_chat_project,
    update_chat_thread,
    upsert_chat_project,
    upsert_chat_legacy_imports,
    upsert_chat_message,
    upsert_chat_settings_merge,
    upsert_chat_settings_merge_if_current,
    write_chat_thread_settings,
    upsert_app_settings,
    upsert_chat_thread,
)

router = APIRouter()
router.include_router(sidebar_sections_router)
router.include_router(project_git_router)

logger = get_logger(__name__)


def _reject_boolean(value: Any) -> Any:
    """bool subclasses int, so lax mode would accept `true` as a number."""
    if isinstance(value, bool):
        raise ValueError("Expected a number, got a boolean.")
    return value


NotABoolean = Annotated[Optional[int], BeforeValidator(_reject_boolean)]
# sqlite INTEGER is signed 64-bit; a wider value raises OverflowError (a 500) when bound.
SqliteInt = Annotated[int, Field(ge = -(2**63), le = 2**63 - 1)]

# llama.cpp uses 0xFFFFFFFF as its "draw one" seed sentinel.
MAX_SAMPLING_SEED = 2**32 - 2
SamplingSeed = Optional[
    Annotated[int, Field(ge = 0, le = MAX_SAMPLING_SEED), BeforeValidator(_reject_boolean)]
]


class ChatRagThreadSource(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    type: Literal["thread"]


class ChatRagKnowledgeBaseSource(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    type: Literal["kb"]
    kbId: str = Field(min_length = 1, max_length = 256)
    moreKbIds: Optional[list[Annotated[str, Field(min_length = 1, max_length = 256)]]] = Field(
        None, max_length = 50
    )


class ChatCompareSettings(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    preset: str
    changed: Optional[list[str]] = None
    recommended: Optional[list[str]] = None
    model: Optional[str] = None


class ChatThreadSettings(BaseModel):
    """The chat settings captured per thread; a thread storing none uses the global ones."""

    # NaN would be stored as a token strict JSON readers cannot parse.
    model_config = ConfigDict(extra = "forbid", allow_inf_nan = False)

    codexFastMode: Optional[bool] = None
    reasoningEnabled: Optional[bool] = None
    reasoningEffort: Optional[
        Literal["none", "minimal", "low", "medium", "high", "max", "xhigh"]
    ] = None
    toolsEnabled: Optional[bool] = None
    codeToolsEnabled: Optional[bool] = None
    # Retired, but still accepted from rows saved earlier.
    imageToolsEnabled: Optional[bool] = None
    webFetchToolsEnabled: Optional[bool] = None
    deepResearchEnabled: Optional[bool] = None
    artifactsEnabled: Optional[bool] = None
    mcpEnabledForChat: Optional[bool] = None
    mcpChatServerIds: Optional[list[str]] = None
    # Never "full": per-chat Full access is the separate fullAccess flag.
    permissionMode: Optional[Literal["ask", "auto", "off"]] = None
    fullAccess: Optional[bool] = None
    ragEnabled: Optional[bool] = None
    ragSource: Optional[
        Annotated[
            Union[ChatRagThreadSource, ChatRagKnowledgeBaseSource],
            Field(discriminator = "type"),
        ]
    ] = None
    ragMode: Optional[Literal["hybrid", "lexical", "dense"]] = None
    ragTopK: Optional[int] = Field(default = None, ge = 1, le = 50)
    ragAutoInject: Optional[Literal["auto", "on", "off"]] = None
    ragAutoInjectMinScore: Optional[float] = Field(default = None, ge = 0, le = 1)
    temperature: Optional[float] = Field(default = None, ge = 0, le = 2)
    topP: Optional[float] = Field(default = None, ge = 0, le = 1)
    # -1 disables top-k.
    topK: Optional[int] = Field(default = None, ge = -1, le = 100)
    minP: Optional[float] = Field(default = None, ge = 0, le = 1)
    minPMode: Optional[Literal["server-default", "custom"]] = None
    repetitionPenalty: Optional[float] = Field(default = None, ge = 1, le = 2)
    presencePenalty: Optional[float] = Field(default = None, ge = 0, le = 2)
    temperatureEdited: Optional[bool] = None
    topPEdited: Optional[bool] = None
    topKEdited: Optional[bool] = None
    minPEdited: Optional[bool] = None
    presencePenaltyEdited: Optional[bool] = None
    researchOverTools: Optional[bool] = None
    autoCompactPercent: Optional[int] = Field(default = None, ge = 10, le = 100)
    seed: SamplingSeed = None
    # Not length-capped: truncating would silently change the chat's prompt.
    systemPrompt: Optional[str] = None
    systemVariables: Optional[str] = None
    maxTokens: Optional[int] = Field(default = None, ge = 1)
    compare: Optional[ChatCompareSettings] = None


class ChatThread(BaseModel):
    id: str
    title: str = "New Chat"
    modelType: Literal["base", "lora", "model1", "model2"]
    modelId: str = ""
    modelGgufVariant: Optional[str] = None
    pairId: Optional[str] = None
    projectId: Optional[str] = None
    archived: bool = False
    createdAt: SqliteInt
    updatedAt: Optional[SqliteInt] = None
    openaiCodeExecContainerId: Optional[str] = None
    anthropicCodeExecContainerId: Optional[str] = None
    forkedFromThreadId: Optional[str] = None
    forkedFromMessageId: Optional[str] = None
    forkBoundaryMessageId: Optional[str] = None
    forkTitleBase: Optional[str] = None
    # Server-set: the scheduled task whose run made this chat.
    scheduledTaskId: Optional[str] = None
    modifiedAt: Optional[int] = None
    sleepUntil: Optional[SqliteInt] = None
    sleepEvent: Optional[Literal["run"]] = None
    settings: Optional[ChatThreadSettings] = None
    systemProject: Optional[str] = None
    memoryOff: bool = Field(default = False, exclude = True)

    @field_serializer("settings")
    def _only_the_keys_the_snapshot_stored(
        self, settings: Optional[ChatThreadSettings]
    ) -> Optional[dict]:
        """An unset key stays absent: a null `seed` means the chat draws its own, not the pinned one."""
        if settings is None:
            return None
        return settings.model_dump(exclude_unset = True)


def thread_from_row(row: dict) -> ChatThread:
    """Lenient read, so newer stored settings fields do not 500 the chat on open."""
    settings = row.get("settings")
    if isinstance(settings, dict):
        row = {**row, "settings": readable_thread_settings(settings)}
    elif settings is not None:
        row = {**row, "settings": None}
    return ChatThread(**row)


def readable_thread_settings(settings: dict) -> Optional[dict]:
    known = {k: v for k, v in settings.items() if k in ChatThreadSettings.model_fields}
    for _ in range(len(known) + 1):
        try:
            ChatThreadSettings.model_validate(known)
            return known
        except ValidationError as exc:
            bad = {str(e["loc"][0]) for e in exc.errors() if e.get("loc")}
            if not bad or not bad & set(known):
                return None
            known = {k: v for k, v in known.items() if k not in bad}
    return None


def _unreadable_thread_settings(stored: dict) -> dict:
    """Carries unreadable stored settings forward, so an older build cannot erase newer fields."""
    readable = readable_thread_settings(stored) or {}
    return {k: v for k, v in stored.items() if k not in readable}


def _settings_write_from_patch(patch: dict) -> Optional[dict]:
    """Storage must run the returned write atomically, so concurrent tabs cannot merge a stale row."""
    replace = "settings" in patch
    merge = "settingsPatch" in patch
    seq = patch.pop("settingsSeq", None)
    writer = patch.pop("settingsWriter", None)
    defaults = patch.pop("settingsDefaults", None)
    if not (replace or merge):
        return None
    incoming = patch.pop("settingsPatch", None)
    if merge:
        patch.pop("settings", None)
    else:
        incoming = patch.pop("settings")
    if incoming is None:
        # Only a clear wipes the column; a merge of nothing leaves the row alone.
        if replace and not merge:
            return {"clear": True, "seq": seq, "writer": writer}
        return None
    return {
        "merge": incoming if merge else None,
        "defaults": defaults if merge else None,
        "replace": None if merge else incoming,
        "seq": seq,
        "writer": writer,
        "keep_unreadable": _unreadable_thread_settings,
    }


_PERMISSION_RANK = {"ask": 0, "auto": 1, "off": 2}


def _permission_rank(settings: dict, inherited: int = _PERMISSION_RANK["auto"]) -> int:
    mode = settings.get("permissionMode")
    if mode is None and settings.get("confirmToolCalls") is not None:
        mode = "ask" if settings["confirmToolCalls"] else "off"
    return _PERMISSION_RANK.get(mode, inherited)


def _refuse_looser_permissions(before: dict, after: dict, **inherited: int) -> None:
    if (
        (after.get("fullAccess") is True and before.get("fullAccess") is not True)
        or (after.get("sandboxLevel") == "low" and before.get("sandboxLevel") != "low")
        or (after.get("confirmToolCalls") is False and before.get("confirmToolCalls") is not False)
        or _permission_rank(after, **inherited) > _permission_rank(before, **inherited)
    ):
        raise HTTPException(
            status_code = 403, detail = "Tool permissions can only be loosened from the Unsloth UI."
        )


def _check_api_thread_settings(conn, before: dict, after: dict) -> None:
    _refuse_looser_permissions(
        before, after, inherited = _permission_rank(chat_settings_in_conn(conn))
    )


def _check_api_chat_settings(_conn, before: dict, after: dict) -> None:
    _refuse_looser_permissions(before, after)


def _api_check(check):
    return check if policy.api_full_access_refused() else None


class ChatThreadPatch(BaseModel):
    title: Optional[str] = None
    # Apply only while the row still holds this title, so a rename beats a background rewrite.
    expectedTitle: Optional[str] = None
    preserveTitleModifiedAt: bool = False
    expectedOpeningMessageId: Optional[str] = None
    modelType: Optional[Literal["base", "lora", "model1", "model2"]] = None
    modelId: Optional[str] = None
    modelGgufVariant: Optional[str] = None
    pairId: Optional[str] = None
    projectId: Optional[str] = None
    archived: Optional[bool] = None
    createdAt: Optional[SqliteInt] = None
    updatedAt: Optional[SqliteInt] = None
    openaiCodeExecContainerId: Optional[str] = None
    anthropicCodeExecContainerId: Optional[str] = None
    sleepUntil: Optional[SqliteInt] = None
    sleepEvent: Optional[Literal["run"]] = None
    # Replaces the whole snapshot, except for anything the client could not read.
    settings: Optional[ChatThreadSettings] = None
    # settingsDefaults fill only the fields this chat has never saved.
    settingsPatch: Optional[ChatThreadSettings] = None
    settingsDefaults: Optional[ChatThreadSettings] = None
    # Orders this writer's own snapshot writes; never compared across writers.
    settingsSeq: Optional[int] = None
    settingsWriter: Optional[str] = None


class ChatMessage(BaseModel):
    id: str
    threadId: str
    parentId: Optional[str] = None
    role: str
    content: Any = Field(default_factory = list)
    attachments: Optional[Any] = None
    metadata: Optional[dict[str, Any]] = None
    createdAt: SqliteInt


class ChatMovedFiles(BaseModel):
    kept: list[str]
    renamed: dict[str, str]
    ownFolder: bool


class ChatThreadPatched(ChatThread):
    movedFiles: Optional[ChatMovedFiles] = None


ProjectMemoryMode = Literal["default", "project_only", "off"]


_SkillName = Annotated[str, Field(max_length = 64)]
SkillChoices = Annotated[dict[_SkillName, bool], Field(max_length = 1000)]


def _instructions_file(value: Optional[str]) -> Optional[str]:
    from core.project_instructions import normalize_instructions_file
    return normalize_instructions_file(value)


InstructionsFile = Annotated[Optional[str], AfterValidator(_instructions_file)]


class ChatProject(BaseModel):
    id: str
    name: str
    instructions: str = ""
    instructionsFile: InstructionsFile = None
    # None inherits account defaults; an empty list disables MCP servers in this project.
    mcpServerIds: Optional[list[str]] = None
    skillChoices: SkillChoices = Field(default_factory = dict)
    folderSkills: bool = False
    rootPath: Optional[str] = None
    sandboxPath: Optional[str] = None
    # Read only: a saved record cannot set the folder.
    workingFolder: Optional[str] = None
    workingFolderStatus: Optional[str] = None
    workingFolderDisplay: Optional[str] = None
    workingFolderBranch: Optional[str] = None
    folder: int = 0
    # Folder to search for a result that does not say where it ran.
    unmarkedFolder: int = 0
    # Edited files of a removed worktree: path to where each was saved.
    savedEdits: Optional[dict[str, str]] = None
    sandboxWorkingFolder: bool = False
    memoryMode: ProjectMemoryMode = "default"
    archived: bool = False
    createdAt: SqliteInt
    updatedAt: SqliteInt
    lastActivityAt: Optional[int] = None


class ChatProjectWorkingFolder(BaseModel):
    model_config = ConfigDict(extra = "forbid", populate_by_name = True)
    native_path_lease: Optional[str] = Field(default = None, alias = "nativePathLease", min_length = 1)
    server_path: Optional[str] = Field(
        default = None, alias = "serverPath", min_length = 1, max_length = 4096
    )

    @model_validator(mode = "after")
    def _exactly_one(self):
        if (self.native_path_lease is None) == (self.server_path is None):
            raise ValueError("Send exactly one of nativePathLease or serverPath.")
        return self


class ChatProjectFolderAccess(BaseModel):
    serverPath: bool = False


class StudioDevice(BaseModel):
    name: Optional[str] = None
    platform: Literal["mac", "windows", "linux"]


class ChatProjectCreate(ChatProject):
    nativePathLease: Optional[str] = Field(default = None, min_length = 1)
    serverPath: Optional[str] = Field(default = None, min_length = 1, max_length = 4096)
    reuseExisting: bool = False


class ProjectFileEntry(BaseModel):
    name: str
    kind: Literal["dir", "file"]
    size: Optional[int] = None
    hidden: bool = False


class ProjectFileListing(BaseModel):
    root: str
    path: str
    entries: list[ProjectFileEntry]
    truncated: bool
    chosen: bool


class ProjectFileMatch(BaseModel):
    path: str
    name: str


class ProjectFileSearch(BaseModel):
    results: list[ProjectFileMatch]
    truncated: bool


class ProjectChange(BaseModel):
    path: str
    status: Literal["modified", "added", "deleted", "renamed", "untracked", "conflicted"]
    oldPath: Optional[str] = None
    added: Optional[int] = None
    removed: Optional[int] = None


class ProjectChanges(BaseModel):
    repo: bool
    branch: Optional[str] = None
    base: Optional[str] = None
    changes: list[ProjectChange]
    truncated: bool


class ProjectFileDiff(BaseModel):
    diff: str
    binary: bool
    truncated: bool


class ChatAgentsMd(BaseModel):
    text: str = ""
    projectInstructions: Optional[str] = None


class ChatProjectInstructions(BaseModel):
    text: str
    source: Literal["text", "file"]
    fileError: Optional[str]


class ChatProjectDeleted(ChatProject):
    """The deleted project, plus the member sandboxes that still hold files."""

    sandboxes_kept: list[str] = []


class ChatProjectPatch(BaseModel):
    name: Optional[str] = None
    instructions: Optional[str] = None
    instructionsFile: InstructionsFile = None
    instructionsFileFor: Optional[str] = None
    mcpServerIds: Optional[list[str]] = None
    # Merged into the saved ones; null restores the skill's switch in Settings.
    skillChoices: Optional[Annotated[dict[_SkillName, Optional[bool]], Field(max_length = 1000)]] = (
        None
    )
    folderSkills: Optional[bool] = None
    # The folder that yes was given for: a yes for any other folder leaves them off.
    folderSkillsFor: Optional[str] = None
    sandboxWorkingFolder: Optional[bool] = None
    memoryMode: Optional[ProjectMemoryMode] = None
    archived: Optional[bool] = None
    createdAt: Optional[SqliteInt] = None
    updatedAt: Optional[SqliteInt] = None


# Advertised so the title repair skips fetching /openapi.json.
_THREAD_PATCH_GUARD_FIELDS = ("expectedTitle", "expectedOpeningMessageId")
THREAD_PATCH_GUARDS = all(
    name in ChatThreadPatch.model_fields for name in _THREAD_PATCH_GUARD_FIELDS
)


class ChatThreadListResponse(BaseModel):
    threads: list[ChatThread]
    threadPatchGuards: bool = False


class ChatProjectListResponse(BaseModel):
    projects: list[ChatProject]


class ChatSidebarRowsRequest(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    archived: bool = False
    projectId: Optional[str] = None
    unfiledOnly: bool = False
    includeIds: Optional[list[str]] = None
    excludeIds: list[str] = Field(default_factory = list)
    sort: Literal["updated", "manual"] = "updated"
    manualOrder: Optional[list[str]] = None
    limit: int = Field(default = 20, ge = 1, le = SIDEBAR_ROWS_MAX_LIMIT)
    cursor: Optional[str] = Field(default = None, max_length = 4096)
    sleeping: bool = False


class ChatSidebarRow(BaseModel):
    """One sidebar row, shaped as the frontend's SidebarItem."""

    id: str
    type: Literal["single", "compare"]
    threadIds: list[str]
    title: str
    createdAt: int
    updatedAt: int
    modifiedAt: Optional[int] = None
    modelIds: Optional[list[str]] = None
    isFork: Optional[bool] = None
    isScheduled: Optional[bool] = None
    threadTitles: Optional[list[str]] = None
    projectId: Optional[str] = None
    sleepUntil: Optional[int] = None
    sleepEvent: Optional[str] = None
    # An awake row whose sleep ended and no client has cleared yet.
    wokeAt: Optional[int] = None


class ChatSidebarRowsResponse(BaseModel):
    rows: list[ChatSidebarRow]
    nextCursor: Optional[str] = None
    hasMore: bool
    total: int
    threadPatchGuards: bool = False
    sleep: bool = False


class ChatSidebarThreadRowsResponse(BaseModel):
    rowIdByThreadId: dict[str, str]


class ChatMessageListResponse(BaseModel):
    messages: list[ChatMessage]


class ChatMessageSyncRequest(BaseModel):
    messages: list[ChatMessage]
    pruneMissing: bool = False
    deletedMessageIds: list[str] = Field(default_factory = list)
    storedMessageIds: list[str] = Field(default_factory = list)


class ChatDeleteRequest(BaseModel):
    ids: list[str]
    delete_files: bool = False
    archived_only: bool = False


class ChatClearRequest(BaseModel):
    # Must exceed what a migrated install can hold: a 422 fails the whole Clear all.
    ids: list[str] = Field(default_factory = list, max_length = 200_000)
    operationId: Optional[str] = Field(default = None, min_length = 1, max_length = 128)


class ChatCountResponse(BaseModel):
    count: int


class ChatExportResponse(BaseModel):
    exportedAt: str
    version: int
    threadCount: int
    projects: list[ChatProject] = Field(default_factory = list)
    threads: list[ChatThread]
    messages: list[ChatMessage]


class ChatInferenceSettings(BaseModel):
    # json.loads accepts NaN/Infinity, which would read back as null.
    model_config = ConfigDict(extra = "forbid", allow_inf_nan = False)

    temperature: Optional[float] = None
    topP: Optional[float] = None
    topK: Optional[float] = None
    minP: Optional[float] = None
    minPMode: Optional[Literal["server-default", "custom"]] = None
    repetitionPenalty: Optional[float] = None
    presencePenalty: Optional[float] = None
    maxSeqLength: Optional[float] = None
    maxTokens: Optional[float] = None
    systemPrompt: Optional[str] = None
    systemVariables: Optional[str] = None
    trustRemoteCode: Optional[bool] = None
    fastMode: Optional[bool] = None
    seed: SamplingSeed = None


class ChatPresetLoadConfig(BaseModel):
    model_config = ConfigDict(extra = "forbid", allow_inf_nan = False)

    customContextLength: Optional[int] = Field(default = None, gt = 0)
    maxSeqLength: Optional[float] = None
    kvCacheDtype: Optional[str] = None
    mlxKvQuant: Optional[
        Literal["auto", "8", "6", "5", "4", "3", "2", "tq-4", "tq-3.5", "tq-3", "tq-2"]
    ] = None
    # Kept because extra="forbid" would 400 saves from clients still sending it.
    mlxKvBits: Optional[Literal[8, 6, 5, 4, 3, 2]] = None
    speculativeType: Optional[str] = None
    specDraftNMax: Optional[int] = Field(default = None, ge = 1, le = 16)
    nParallel: Optional[int] = Field(default = None, ge = PARALLEL_MIN, le = PARALLEL_MAX)
    reasoningBudget: NotABoolean = Field(default = None, ge = -1, le = 2_147_483_647)
    reasoningBudgetMessage: Optional[str] = None
    # The normalizer always emits these keys and extra="forbid" would 400 the save.
    nBatch: NotABoolean = Field(default = None, ge = BATCH_MIN, le = BATCH_MAX)
    nUbatch: NotABoolean = Field(default = None, ge = BATCH_MIN, le = BATCH_MAX)
    loadMode: Optional[Literal["auto", "none", "mmap", "mlock", "mmap+mlock", "dio"]] = None
    specDraftCacheDtype: Optional[str] = None
    ctxCheckpoints: NotABoolean = Field(default = None, ge = 0, le = CTX_CHECKPOINTS_MAX)
    cacheRam: NotABoolean = Field(default = None, ge = -1, le = CACHE_RAM_MAX_MIB)
    tensorParallel: Optional[bool] = None
    disableVision: Optional[bool] = None
    gpuMemoryMode: Optional[Literal["manual"]] = None
    gpuLayers: Optional[int] = None
    nCpuMoe: Optional[int] = Field(default = None, ge = 0)

    @field_validator("reasoningBudgetMessage")
    @classmethod
    def _validate_reasoning_budget_message(cls, value: Optional[str]) -> Optional[str]:
        return None if value is None else validate_reasoning_budget_message(value)


class ChatPreset(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    name: str
    params: ChatInferenceSettings
    loadConfig: Optional[ChatPresetLoadConfig] = None


class ChatResearchWebsitePolicy(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    # 253 is the maximum length of a DNS name.
    allowedDomains: list[Annotated[str, Field(max_length = 253)]] = Field(
        default_factory = list, max_length = 1_000
    )
    blockedDomains: list[Annotated[str, Field(max_length = 253)]] = Field(
        default_factory = list, max_length = 1_000
    )


class ChatResearchMcpSource(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    serverId: str = Field(min_length = 1, max_length = 200)
    tool: str = Field(min_length = 1, max_length = 500)


class ChatSettingsPayload(BaseModel):
    model_config = ConfigDict(extra = "forbid", allow_inf_nan = False)

    # Omitted means no change; [] unpins all.
    pinnedChatIds: list[
        Annotated[str, Field(strict = True, min_length = 1, max_length = MAX_PINNED_CHAT_ID_LENGTH)]
    ] = Field(default_factory = list, max_length = MAX_PINNED_CHAT_IDS)
    inferenceParams: Optional[ChatInferenceSettings] = None
    # Deep-merged per key so patching one model keeps the others.
    inferenceParamsByModel: Optional[dict[str, ChatInferenceSettings]] = None
    # Keys removed from each model's saved entry before this patch merges; never stored.
    forgetInferenceParamsByModel: Optional[
        dict[str, Annotated[list[str], Field(max_length = 64)]]
    ] = Field(default = None, max_length = 1_000)
    rememberParamsPerModel: Optional[bool] = None
    customPresets: Optional[list[ChatPreset]] = None
    editCustomPresets: Optional[dict[str, Optional[ChatPreset]]] = Field(
        default = None, max_length = 1_000
    )
    activePreset: Optional[str] = None
    activePresetSource: Optional[Literal["builtin-default", "custom", "modified"]] = None
    presetEditedKeys: Optional[dict[Literal[PRESET_EDITED_KEYS], bool]] = None
    autoTitle: Optional[bool] = None
    reasoningEffort: Optional[
        Literal["none", "minimal", "low", "medium", "high", "max", "xhigh"]
    ] = None
    preserveThinking: Optional[bool] = None
    collapseHtmlArtifacts: Optional[bool] = None
    allowArtifactNetworkAccess: Optional[bool] = None
    searchImages: Optional[bool] = None
    autoHealToolCalls: Optional[bool] = None
    nudgeToolCalls: Optional[bool] = None
    deduplicateToolCalls: Optional[bool] = None
    maxToolCallsPerMessage: Optional[int] = Field(default = None, ge = 0)
    toolCallTimeout: Optional[int] = Field(default = None, ge = 1)

    reasoningEnabled: Optional[bool] = None
    toolsEnabled: Optional[bool] = None
    codeToolsEnabled: Optional[bool] = None
    # Retired, but still accepted from rows saved earlier.
    imageToolsEnabled: Optional[bool] = None
    webFetchToolsEnabled: Optional[bool] = None
    deepResearchEnabled: Optional[bool] = None
    researchWebsitePolicy: Optional[ChatResearchWebsitePolicy] = None
    researchMcpSources: Optional[list[ChatResearchMcpSource]] = Field(default = None, max_length = 20)
    # Seconds per model request; zero leaves the total wall clock off.
    researchModelTimeoutSeconds: Optional[int] = Field(default = None, ge = 0, le = 365 * 24 * 3600)
    artifactsEnabled: Optional[bool] = None
    showCanvasMenuItem: Optional[bool] = None
    mcpEnabledForChat: Optional[bool] = None
    # The apps new chats start with; [] means every enabled one.
    mcpChatServerIds: Optional[list[Annotated[str, Field(max_length = 256)]]] = Field(
        default = None, max_length = 64
    )
    confirmToolCalls: Optional[bool] = None
    # "full" (Full access) is session-only by design and never persisted.
    permissionMode: Optional[Literal["ask", "auto", "off"]] = None
    sandboxLevel: Optional[Literal["high", "low"]] = None
    ragSource: Optional[
        Annotated[
            Union[ChatRagThreadSource, ChatRagKnowledgeBaseSource],
            Field(discriminator = "type"),
        ]
    ] = None
    ragMode: Optional[Literal["hybrid", "lexical", "dense"]] = None
    ragTopK: Optional[int] = Field(default = None, ge = 1, le = 50)
    ragAutoInject: Optional[Literal["auto", "on", "off"]] = None
    ragAutoInjectMinScore: Optional[float] = Field(default = None, ge = 0, le = 1)
    ragOcrScanned: Optional[bool] = None
    ragCaptionFigures: Optional[bool] = None
    speculativeType: Optional[Literal["auto", "ngram", "off"]] = None
    gpuMemoryMode: Optional[Literal["auto", "manual"]] = None
    expandQuantizations: Optional[bool] = None
    showAllQuantizations: Optional[bool] = None
    fitOnDeviceOnly: Optional[bool] = None
    autoCompactEnabled: Optional[bool] = None
    autoCompactPercent: Optional[int] = Field(default = None, ge = 0, le = 100)
    autoCompactPercentByModel: Optional[
        dict[
            Annotated[str, StringConstraints(min_length = 1, max_length = 1024)],
            Annotated[int, Field(ge = 0, le = 100)],
        ]
    ] = None
    keepRunningWhenTabClosed: Optional[bool] = None
    contextPolicy: Optional[Literal["inherit", "checkpoint", "rolling"]] = None
    compactionHeadroomRatio: Optional[float] = Field(default = None, ge = 0.0, le = 0.9)

    @field_validator("pinnedChatIds")
    @classmethod
    def _unique_pinned_chat_ids(cls, value: list[str]) -> list[str]:
        if any(0xD800 <= ord(character) <= 0xDFFF for id in value for character in id):
            raise ValueError("pinnedChatIds must contain valid Unicode")
        if len(value) != len(set(value)):
            raise ValueError("pinnedChatIds must not contain duplicate IDs")
        return value

    @field_validator("researchModelTimeoutSeconds", "maxToolCallsPerMessage", mode = "before")
    @classmethod
    def _not_a_boolean(cls, value: Any) -> Any:
        # bool subclasses int, so False would persist as the 0 sentinel for every later run.
        if isinstance(value, bool):
            raise ValueError("Expected an integer, got a boolean.")
        return value

    @field_validator("researchModelTimeoutSeconds")
    @classmethod
    def _run_route_accepts_it(cls, value: Optional[int]) -> Optional[int]:
        # The run route accepts 0 or >= 10; a persisted 1..9 would 400 every run.
        if value is not None and 0 < value < 10:
            raise ValueError("researchModelTimeoutSeconds must be 0 (unlimited) or at least 10")
        return value


class ChatSettingsResponse(BaseModel):
    settings: dict[str, Any]


class ConditionalChatSettingsPayload(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    expected: ChatSettingsPayload
    expectedAbsent: list[str] = Field(default_factory = list)
    expectedAbsentPaths: list[list[str]] = Field(default_factory = list)
    patch: ChatSettingsPayload
    operationId: Optional[Annotated[str, Field(strict = True, min_length = 1, max_length = 128)]] = None
    unpinnedChatIds: list[
        Annotated[str, Field(strict = True, min_length = 1, max_length = MAX_PINNED_CHAT_ID_LENGTH)]
    ] = Field(default_factory = list, max_length = MAX_PINNED_CHAT_IDS)

    # Superseded queued pins, acknowledged so a delayed one is never applied.
    cancelledOperationIds: list[
        Annotated[str, Field(strict = True, min_length = 1, max_length = 128)]
    ] = Field(default_factory = list, max_length = MAX_PINNED_CHAT_IDS)

    @field_validator("unpinnedChatIds", "cancelledOperationIds")
    @classmethod
    def _unique_unpinned_ids(cls, value: list[str]) -> list[str]:
        return ChatSettingsPayload._unique_pinned_chat_ids(value)

    @field_validator("operationId")
    @classmethod
    def _valid_operation_id(cls, value: Optional[str]) -> Optional[str]:
        if value is not None and any(0xD800 <= ord(character) <= 0xDFFF for character in value):
            raise ValueError("operationId must contain valid Unicode")
        return value

    @model_validator(mode = "after")
    def _operation_is_pin_only(self):
        if (
            self.operationId is not None
            or "unpinnedChatIds" in self.model_fields_set
            or "cancelledOperationIds" in self.model_fields_set
        ) and self.patch.model_fields_set != {"pinnedChatIds"}:
            raise ValueError("Pin operation metadata requires a pinnedChatIds-only patch")
        if set(self.unpinnedChatIds).intersection(self.patch.pinnedChatIds):
            raise ValueError("An unpinned chat ID cannot also be pinned in the same patch")
        return self

    @field_validator("expectedAbsent")
    @classmethod
    def _known_absent_fields(cls, value: list[str]) -> list[str]:
        unknown = set(value) - set(ChatSettingsPayload.model_fields)
        if unknown:
            unknown_names = ", ".join(sorted(unknown))
            raise ValueError(f"Unknown chat settings field(s): {unknown_names}")
        return value

    @field_validator("expectedAbsentPaths")
    @classmethod
    def _known_absent_paths(cls, value: list[list[str]]) -> list[list[str]]:
        for path in value:
            if len(path) < 2 or any(not segment for segment in path):
                raise ValueError("Expected-absent paths require at least two non-empty segments")
            if path[0] not in ChatSettingsPayload.model_fields:
                raise ValueError(f"Unknown chat settings field: {path[0]}")
        return value


class ConditionalChatSettingsResponse(ChatSettingsResponse):
    applied: bool


class ChatPinsResponse(BaseModel):
    pinnedIds: list[str] = Field(default_factory = list)


class ChatPinsMigrationRequest(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    ids: list[
        Annotated[str, Field(strict = True, min_length = 1, max_length = MAX_PINNED_CHAT_ID_LENGTH)]
    ] = Field(max_length = MAX_PINNED_CHAT_IDS)

    @field_validator("ids")
    @classmethod
    def _unique_ids(cls, value: list[str]) -> list[str]:
        return ChatSettingsPayload._unique_pinned_chat_ids(value)


class ChatMessagesBatchRequest(BaseModel):
    threadIds: list[str]
    view: Literal["full", "search"] = "full"
    knownRevisions: Optional[dict[str, str]] = None
    pageBytes: Optional[int] = Field(default = None, ge = 1)
    after: Optional[str] = None


class ChatMessagesBatchResponse(BaseModel):
    messagesByThreadId: dict[str, list[ChatMessage]]


class ChatMessagesSearchRequest(BaseModel):
    terms: list[Annotated[str, Field(min_length = 1)]] = Field(min_length = 1, max_length = 64)
    threadIds: Optional[list[str]] = None


class ChatTermMatches(BaseModel):
    userThreadIds: list[str]
    otherThreadIds: list[str]


class ChatMessagesSearchResponse(BaseModel):
    matches: list[ChatTermMatches]


class ChatMessageCountsResponse(BaseModel):
    countsByThreadId: dict[str, int]


class ChatImportLedgerResponse(BaseModel):
    threadIds: list[str]


class ChatImportLedgerRecordRequest(BaseModel):
    threadIds: list[str] = Field(default_factory = list, max_length = 10_000)


class ChatImportLedgerRecordResponse(BaseModel):
    # accepted counts deduped non-empty ids; inserted counts only new rows.
    accepted: int
    inserted: int


# Clients tell two opposite 409s apart by this header; main.py must expose it.
CONFLICT_KIND_HEADER = "X-Unsloth-Conflict-Kind"
# Format: thread before,after,history before,after; read inside the write's transaction.
CHAT_REVISION_HEADER = "X-Unsloth-Chat-Revision"
CHAT_SOURCE_HEADER = "X-Unsloth-Chat-Source"
CHAT_AFTER_HEADER = "X-Unsloth-Chat-After"


def _set_revision_header(response: Optional[Response], probe: dict) -> None:
    span = chat_revision_span(probe)
    if response is not None and span is not None:
        (thread_before, history_before), (thread_after, history_after) = span
        response.headers[CHAT_REVISION_HEADER] = (
            f"{thread_before},{thread_after},{history_before},{history_after}"
        )


def _conflict_headers(exc: Exception) -> dict:
    kind = "thread-collision"
    if isinstance(exc, ChatMessageProtectedError):
        kind = "protected"
    elif isinstance(exc, ChatMessagesMissingError):
        kind = "missing"
    return {CONFLICT_KIND_HEADER: kind}


@router.get("/threads", response_model = ChatThreadListResponse)
def list_threads(
    model_type: Optional[str] = Query(None),
    pair_id: Optional[str] = Query(None),
    project_id: Optional[str] = Query(None),
    include_archived: bool = Query(True),
    current_subject: str = Depends(get_current_subject),
):
    threads = list_chat_threads(
        model_type = model_type,
        pair_id = pair_id,
        project_id = project_id,
        include_archived = include_archived,
        include_system = False,
    )
    return ChatThreadListResponse(
        threads = [thread_from_row(t) for t in threads],
        threadPatchGuards = THREAD_PATCH_GUARDS,
    )


@router.post(
    "/sidebar/rows",
    response_model = ChatSidebarRowsResponse,
    response_model_exclude_unset = True,
)
def list_sidebar_rows(
    payload: ChatSidebarRowsRequest, current_subject: str = Depends(get_current_subject)
):
    """One page of sidebar rows, compare pairs grouped before the limit."""
    try:
        page = list_chat_sidebar_rows(
            archived = payload.archived,
            project_id = payload.projectId,
            unfiled_only = payload.unfiledOnly,
            include_ids = payload.includeIds,
            exclude_ids = payload.excludeIds,
            sort = payload.sort,
            manual_order = payload.manualOrder,
            limit = payload.limit,
            cursor = payload.cursor,
            sleeping = payload.sleeping,
        )
    except SidebarCursorError as exc:
        raise HTTPException(status_code = 400, detail = str(exc)) from exc
    return ChatSidebarRowsResponse(**page, threadPatchGuards = THREAD_PATCH_GUARDS, sleep = True)


_SIDEBAR_THREAD_ROWS_MAX = 500


@router.get("/sidebar/thread-rows", response_model = ChatSidebarThreadRowsResponse)
def sidebar_thread_rows(
    thread_ids: list[str] = Query(default_factory = list),
    current_subject: str = Depends(get_current_subject),
):
    if len(thread_ids) > _SIDEBAR_THREAD_ROWS_MAX:
        raise HTTPException(
            status_code = 400,
            detail = f"At most {_SIDEBAR_THREAD_ROWS_MAX} thread ids per request",
        )
    return ChatSidebarThreadRowsResponse(rowIdByThreadId = lookup_chat_sidebar_row_ids(thread_ids))


def _missing_project_error(project_id: Optional[str]) -> HTTPException:
    return HTTPException(status_code = 404, detail = f"Project {project_id} not found")


def _missing_thread_error(thread_id: str) -> HTTPException:
    return HTTPException(status_code = 404, detail = f"Thread {thread_id} not found")


def _deleted_thread_error(thread_id: str) -> HTTPException:
    return HTTPException(status_code = 410, detail = f"Thread {thread_id} was deleted")


@contextlib.contextmanager
def _files_follow(thread_id: str, write: dict[str, Any]):
    from core.inference import moved_chats
    if "projectId" not in write:
        yield None
        return
    try:
        with moved_chats.files_follow(thread_id, write["projectId"]) as moved:
            yield moved
    except ProjectWorkspaceUnavailableError as exc:
        raise _project_workspace_unavailable_error(exc) from exc
    except OSError as exc:
        raise log_and_http_error(
            exc,
            500,
            f"The chat was not moved, because its files could not be copied: {exc.strerror or exc}.",
            event = "chat_history.copy_moved_files_failed",
            log = logger,
        ) from exc


@router.post("/threads", response_model = ChatThread)
def save_thread(
    payload: ChatThread,
    current_subject: str = Depends(get_current_subject),
    response: Response = None,
):
    if payload.projectId and get_chat_project(payload.projectId) is None:
        raise _missing_project_error(payload.projectId)
    _refuse_system_move(payload.id, payload.projectId)
    if payload.memoryOff and get_chat_thread(payload.id) is None:
        upsert_app_settings({"memory_disabled:" + payload.id: True}, read_back = False)
    try:
        write = payload.model_dump()
        with _files_follow(payload.id, write), chat_revision_probe(payload.id) as probe:
            saved = upsert_chat_thread(write, check_settings = _api_check(_check_api_thread_settings))
        _set_revision_header(response, probe)
        return thread_from_row(saved)
    except ChatThreadDeletedError as exc:
        raise _deleted_thread_error(payload.id) from exc
    except sqlite3.IntegrityError as exc:
        # The project can be deleted before this insert (FK failure); report 404, not 500.
        if not payload.projectId:
            raise
        raise _missing_project_error(payload.projectId) from exc


_REVISION_THREADS_MAX = 50


class ChatHistoryRevisionResponse(BaseModel):
    revision: int
    threads: dict[str, int]


@router.get("/revision", response_model = ChatHistoryRevisionResponse)
def chat_history_revision(
    response: Response,
    thread_id: list[str] = Query(default_factory = list, alias = "threadId"),
    current_subject: str = Depends(get_current_subject),
):
    """Change counters other devices poll, so a chat open elsewhere picks up writes made here."""
    if len(thread_id) > _REVISION_THREADS_MAX:
        raise HTTPException(
            status_code = 400,
            detail = f"At most {_REVISION_THREADS_MAX} thread ids per request",
        )
    revision, threads = get_chat_history_revisions(thread_id)
    if len(thread_id) == 1:
        # A deleted thread and a thread predating the counters both read zero.
        if threads[thread_id[0]] or get_chat_thread(thread_id[0]) is not None:
            response.headers[CHAT_SOURCE_HEADER] = chat_revision_source()
    return ChatHistoryRevisionResponse(revision = revision, threads = threads)


@router.get("/threads/{thread_id}", response_model = ChatThread)
def get_thread(thread_id: str, current_subject: str = Depends(get_current_subject)):
    thread = get_chat_thread(thread_id)
    if thread is None:
        raise HTTPException(status_code = 404, detail = f"Thread {thread_id} not found")
    system = thread_system_project(thread_id) if thread.get("projectId") else None
    return thread_from_row({**thread, "systemProject": system})


def _refuse_system_thread(thread_id: str) -> None:
    if thread_system_project(thread_id):
        raise HTTPException(
            status_code = 409, detail = "The agent writes this conversation; use the Agent window."
        )


def _refuse_system_threads(
    payload: ChatDeleteRequest, _subject: str = Depends(get_current_subject)
) -> None:
    for thread_id in payload.ids:
        _refuse_system_thread(thread_id)


def _refuse_system_project(project_id: str, _subject: str = Depends(get_current_subject)) -> None:
    if (get_chat_project(project_id) or {}).get("system"):
        raise HTTPException(
            status_code = 409, detail = "This project belongs to the agent; use the Agent window."
        )


# Route dependencies: the agent's own delete calls the functions below without them.
_NOT_THE_AGENTS_THREADS = [Depends(_refuse_system_threads)]
_NOT_THE_AGENTS_PROJECT = [Depends(_refuse_system_project)]


def _refuse_system_move(thread_id: str, project_id: Optional[str]) -> None:
    if thread_system_project(thread_id):
        if (get_chat_thread(thread_id) or {}).get("projectId") != project_id:
            _refuse_system_thread(thread_id)
    elif project_id:
        _refuse_system_project(project_id)


@router.patch("/threads/{thread_id}", response_model = ChatThreadPatched)
def patch_thread(
    thread_id: str,
    payload: ChatThreadPatch,
    current_subject: str = Depends(get_current_subject),
    response: Response = None,
):
    patch = payload.model_dump(exclude_unset = True)
    expected_title = patch.pop("expectedTitle", None)
    preserve_title_modified_at = patch.pop("preserveTitleModifiedAt", False)
    expected_opening_message_id = patch.pop("expectedOpeningMessageId", None)
    for field in ("title", "modelType", "modelId", "archived", "createdAt", "updatedAt"):
        if field in patch and patch[field] is None:
            raise HTTPException(status_code = 400, detail = f"{field} cannot be null")
    if patch.get("projectId") and get_chat_project(patch["projectId"]) is None:
        raise _missing_project_error(patch["projectId"])
    if "projectId" in patch:
        _refuse_system_move(thread_id, patch["projectId"])
    settings_write = _settings_write_from_patch(patch)
    if settings_write is not None:
        settings_write["check_settings"] = _api_check(_check_api_thread_settings)
    try:
        with _files_follow(thread_id, patch) as moved, chat_revision_probe(thread_id) as probe:
            thread = update_chat_thread(
                thread_id,
                patch,
                expected_title = expected_title,
                preserve_title_modified_at = preserve_title_modified_at,
                expected_opening_message_id = expected_opening_message_id,
                settings_write = settings_write,
            )
            if thread is None:
                raise HTTPException(status_code = 404, detail = f"Thread {thread_id} not found")
    except sqlite3.IntegrityError as exc:
        if not patch.get("projectId"):
            raise
        raise _missing_project_error(patch["projectId"]) from exc
    except ChatThreadPreconditionFailed:
        raise HTTPException(
            status_code = 409,
            detail = f"Thread {thread_id} changed since it was read",
        )
    _set_revision_header(response, probe)
    if moved is None or not (moved.kept or moved.renamed):
        return thread_from_row(thread)
    return ChatThreadPatched(
        **dict(thread_from_row(thread)),
        movedFiles = ChatMovedFiles(
            kept = moved.kept, renamed = moved.renamed, ownFolder = moved.own_folder
        ),
    )


def _cancel_deleted_research_runs(request: Request, run_ids: list[str]) -> None:
    supervisor = getattr(request.app.state, "research_supervisor", None)
    if supervisor is None and not policy.installation_has_managed_accounts():
        return
    for run_id in run_ids:
        try:
            cancel_account_run(request, run_id, supervisor_name = "research_supervisor")
        except Exception:  # noqa: BLE001 - cancellation is best-effort after commit
            logger.warning(
                "chat_history.cancel_deleted_research_failed run_id=%s",
                run_id,
                exc_info = True,
            )


def _cancel_research_runs(request: Request, run_ids: list[str]) -> None:
    if not run_ids:
        return
    try:
        from storage import research_runs_db
    except Exception:  # noqa: BLE001 - research storage optional/unavailable
        return
    supervisor = getattr(request.app.state, "research_supervisor", None)
    for run_id in run_ids:
        # Signal the supervisor first: the row is usually gone, so request_cancel raises.
        if supervisor is not None or policy.installation_has_managed_accounts():
            try:
                cancel_account_run(request, run_id, supervisor_name = "research_supervisor")
            except Exception:  # noqa: BLE001
                logger.warning("Could not signal research run %s", run_id, exc_info = True)
        try:
            research_runs_db.request_cancel(run_id)
        except Exception:  # noqa: BLE001
            pass


def _cancel_active_generations(thread_ids: list[str]) -> None:
    """Stops generations so a late tool call cannot recreate the sandbox; best effort."""
    if not thread_ids:
        return
    try:
        # Before the sandbox goes: each task holds its session in flight until it exits.
        from core.inference.tool_tasks import stop_threads
        stop_threads(thread_ids)
    except Exception:  # noqa: BLE001 - never block a delete on this
        logger.warning("Could not stop background tasks of deleted chats", exc_info = True)
    try:
        from state import active_generations
    except Exception:  # noqa: BLE001 - never block a delete on this
        return
    for thread_id in thread_ids:
        try:
            active_generations.cancel_thread(thread_id)
        except Exception:  # noqa: BLE001
            continue


def _cancel_chat_generation_runs(request: Request, run_ids: list[str]) -> None:
    if not run_ids:
        return
    for run_id in run_ids:
        try:
            cancel_account_run(request, run_id, supervisor_name = "chat_generation_supervisor")
        except Exception:  # noqa: BLE001 - deletion must still complete
            logger.warning("Could not signal chat generation run %s", run_id, exc_info = True)


@router.delete("/threads", dependencies = _NOT_THE_AGENTS_THREADS)
async def delete_threads(
    payload: ChatDeleteRequest,
    request: Request,
    current_subject: str = Depends(get_current_subject),
):
    from starlette.concurrency import run_in_threadpool

    from core.inference.tools import drop_attachment_copies

    # Before the rows go, so a thread id that comes back in the gap is cut here.
    cutoff = _archive_cutoff()
    files = await run_in_threadpool(chat_attachment_files, payload.ids)
    try:
        deleted_research_run_ids, deleted_chat_run_ids = await run_in_threadpool(
            delete_chat_threads_with_active_runs,
            payload.ids,
            archived_only = payload.archived_only,
        )
    except ChatNotArchivedError as exc:
        raise HTTPException(
            status_code = 409, detail = {"code": "chat_not_archived", "message": str(exc)}
        ) from exc
    _cancel_research_runs(request, deleted_research_run_ids)
    _cancel_chat_generation_runs(request, deleted_chat_run_ids)
    _cancel_active_generations(payload.ids)
    removed, kept = await _remove_sandboxes(payload.ids, payload.delete_files)
    await run_in_threadpool(drop_attachment_copies, files)
    await run_in_threadpool(_remove_thread_rag_data, payload.ids, cutoff = cutoff)
    await run_in_threadpool(_forget_claude_agent_sessions, payload.ids)
    await run_in_threadpool(_forget_prompts, payload.ids)
    await run_in_threadpool(chat_originals.sweep)
    await run_in_threadpool(reclaim_free_space)
    return {"status": "deleted", "sandboxes_removed": removed, "sandboxes_kept": kept}


class TemporaryChatsEnded(BaseModel):
    ids: list[str] = Field(max_length = 1000)


@router.post("/temporary/ended")
def end_temporary_chats(
    payload: TemporaryChatsEnded, current_subject: str = Depends(get_current_subject)
) -> dict[str, list[str]]:
    from core.inference.tools import remove_tool_outputs
    from state.active_generations import active_thread_ids

    busy = set(active_thread_ids(current_account_id()))
    kept = []
    for thread_id in dict.fromkeys(payload.ids):
        if get_chat_thread(thread_id) is not None:
            continue
        if thread_id in busy or not remove_tool_outputs(thread_id):
            kept.append(thread_id)
        _forget_prompts([thread_id])
    return {"kept": kept}


def _forget_prompts(thread_ids) -> None:
    """A reply that still runs would put them back, so its chat is forgotten when it ends."""
    from core.inference.llama_cpp import forget_chats
    from state.active_generations import when_idle

    when_idle(thread_ids, partial(forget_chats, current_account_id()))


def _forget_claude_agent_sessions(thread_ids) -> None:
    if not is_owner_context():
        return
    try:
        from core.inference import claude_agent_sessions
    except Exception:
        return
    for thread_id in thread_ids or []:
        try:
            claude_agent_sessions.forget(str(thread_id))
        except Exception:
            logger.warning("Could not remove the Claude Agent session for %s", thread_id)


def _archive_cutoff() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()


def _remove_thread_rag_data(thread_ids, *, cutoff: "str | None" = None) -> None:
    try:
        from core.rag import conversation_archive
    except Exception:
        return
    for thread_id in thread_ids or []:
        # A recreated id's archive is still cleared up to the cutoff, so deleted chat isn't recalled.
        recreated = get_chat_thread(str(thread_id)) is not None
        if recreated and not cutoff:
            continue
        created_before = cutoff if recreated else None
        try:
            conversation_archive.delete_for_thread(str(thread_id), created_before = created_before)
        except Exception:
            logger.warning("Could not remove the conversation archive for %s", thread_id)
        try:
            conversation_archive.delete_thread_documents(
                str(thread_id), created_before = created_before
            )
        except Exception:
            logger.warning("Could not remove the uploaded documents for %s", thread_id)


def _fork_document_cutoff(
    source_thread_id: str, branch_message_id: Optional[str], client_now_ms: int
) -> Optional[str]:
    """Upload cutoff for a fork, shifted by browser-to-server clock skew."""
    import time
    from datetime import datetime, timezone

    if not branch_message_id:
        return None
    next_at = next_message_created_at(source_thread_id, branch_message_id)
    if next_at is None:
        return None
    skew_ms = int(time.time() * 1000) - client_now_ms
    return datetime.fromtimestamp((next_at + skew_ms) / 1000, timezone.utc).isoformat()


def _copy_thread_rag_documents(
    source_thread_id: str,
    thread_id: str,
    *,
    created_before: Optional[str] = None,
) -> bool:
    """False means some uploads were left behind."""
    try:
        from core.rag import conversation_archive
        from storage import rag_db

        if not rag_db.rag_available():
            return not conversation_archive.thread_has_documents(source_thread_id)
        document_ids, missed = conversation_archive.copy_thread_documents(
            source_thread_id, thread_id, created_before = created_before
        )
        if get_chat_thread(thread_id) is None:
            conversation_archive.delete_thread_documents(thread_id)
            return False
        if not document_ids and get_chat_thread(source_thread_id) is None:
            return False
        remap_chat_thread_document_ids(thread_id, document_ids)
        return not missed
    except Exception:
        logger.warning(
            "Could not copy the uploaded documents of %s to %s",
            source_thread_id,
            thread_id,
            exc_info = True,
        )
        return False


async def _remove_sandboxes(thread_ids, delete_files: bool) -> "tuple[int, list[str]]":
    from starlette.concurrency import run_in_threadpool

    @one_reference_scan(thread_ids)
    def _remove() -> "tuple[int, list[str]]":
        from core.inference.tools import (
            record_kept_sandbox,
            remove_session_sandbox,
            sandbox_removal_deferred,
            session_sandbox_has_files,
        )
        from storage.studio_db import sandbox_is_referenced_elsewhere

        removed, kept = 0, []
        for thread_id in thread_ids:
            # Another tab may have recreated this id; its folder is not ours to take.
            if get_chat_thread(thread_id) is not None:
                continue
            _drop_file_history(thread_id)
            # A fork clones message cards, so the source's files still show in a kept chat.
            if delete_files and sandbox_is_referenced_elsewhere(thread_id):
                if session_sandbox_has_files(thread_id):
                    kept.append(thread_id)
                    # Recorded as kept so orphan collection takes it once the last fork goes.
                    record_kept_sandbox(thread_id)
                continue
            # Recheck: the reference scan is slow and the chat can be recreated meanwhile.
            if get_chat_thread(thread_id) is not None:
                continue
            if remove_session_sandbox(thread_id, delete_files = delete_files):
                removed += 1
            # A deferred removal counts as kept: the running call can still write a file.
            elif sandbox_removal_deferred(thread_id) or session_sandbox_has_files(thread_id):
                kept.append(thread_id)
        return removed, kept

    try:
        result = await run_in_threadpool(_remove)
    except Exception:
        logger.warning("chat_history.sandbox_cleanup_failed", exc_info = True)
        return 0, []
    from core.inference.tools import collect_orphaned_project_workspaces

    await run_in_threadpool(collect_orphaned_project_workspaces)
    return result


@router.get("/attachments")
def list_attachments(
    limit: Annotated[int, Query(ge = 1, le = 100)] = 50,
    offset: Annotated[int, Query(ge = 0, le = 2**63 - 1)] = 0,
    current_subject: str = Depends(get_current_subject),
) -> dict:
    """One bounded page of chat uploads for the settings Data tab."""
    attachments, next_offset = list_chat_attachments_page(limit = limit, offset = offset)
    return {"attachments": attachments, "nextOffset": next_offset}


def _decode_attachment_base64(payload: str) -> bytes:
    """validate=False would silently drop bad characters and serve corrupt bytes."""
    import base64

    # Imported parts can keep a data URL; base64 has no ':', so no payload is cut.
    if payload[:5].lower() == "data:" and "," in payload:
        payload = payload.split(",", 1)[1]
    normalized = "".join(payload.split())
    altchars = b"-_" if ("-" in normalized or "_" in normalized) else None
    normalized += "=" * (-len(normalized) % 4)
    try:
        return base64.b64decode(normalized, altchars = altchars, validate = True)
    except Exception as exc:  # noqa: BLE001 - corrupt stored payload
        raise HTTPException(status_code = 422, detail = "Attachment data is corrupt") from exc


# The pasted_text tag must match attachmentContentText in pasted-text.ts.
_ATTACHMENT_TAG_RE = re.compile(r"<(attachment|pasted_text) name=[^\n]*>\n(.*)\n</\1>", re.DOTALL)
_ATTACHMENT_LABEL_RE = re.compile(r"\[(?:PDF|DOCX|HTML|ODS|ODT|XLSX|PPTX|RTF): [^\n]*\]\n")


def _attachment_body_text(text: str) -> str:
    tagged = _ATTACHMENT_TAG_RE.fullmatch(text)
    if tagged:
        return tagged.group(2)
    labelled = _ATTACHMENT_LABEL_RE.match(text)
    return text[labelled.end() :] if labelled else text


_AUDIO_FORMAT_MEDIA_TYPES = {
    "mp3": "audio/mpeg",
    "wav": "audio/wav",
    "ogg": "audio/ogg",
    "flac": "audio/flac",
}


def _safe_image_media_type(media_type: str) -> str:
    """Only raster types are echoed; imported HTML or SVG would run with the app origin."""
    lowered = media_type.strip().lower()
    if lowered.startswith("image/") and lowered != "image/svg+xml":
        return lowered
    return "application/octet-stream"


@router.post("/attachment-originals")
def upload_attachment_original(
    file: UploadFile = File(...), current_subject: str = Depends(get_current_subject)
) -> dict:
    """Store an attachment's original file; the message records the returned hash. Any name is
    taken, since the python tool reads every text and code format. Sync, so disk writes run in
    the threadpool."""
    try:
        sha256, size = chat_originals.save(
            iter(lambda: file.file.read(1024 * 1024), b""),
            chat_originals.max_bytes(file.filename or ""),
        )
    except chat_originals.TooLarge:
        raise HTTPException(status_code = 413, detail = f"{file.filename} is too large")
    chat_originals.sweep()
    return {"sha256": sha256, "sizeBytes": size}


@router.get("/attachments/{message_id}/{attachment_id}/file")
def get_attachment_file(
    message_id: str,
    attachment_id: str,
    current_subject: str = Depends(get_current_subject),
):
    """Serve one attachment's stored content: a document's original file, image, audio or video
    bytes, or extracted text."""
    import urllib.parse

    from fastapi.responses import FileResponse, Response

    attachment = get_chat_attachment(message_id, attachment_id)
    if attachment is None:
        raise HTTPException(status_code = 404, detail = "Attachment not found")

    original = chat_originals.path_for(attachment)
    if original is not None:
        return FileResponse(
            original,
            media_type = "application/octet-stream",
            headers = {"X-Content-Type-Options": "nosniff"},
        )

    attachment_content_type = attachment.get("contentType")
    texts: list[str] = []
    for part in attachment.get("content") or []:
        if not isinstance(part, dict):
            continue
        image = part.get("image")
        if isinstance(image, str) and image[:5].lower() == "data:":
            header, _, payload = image.partition(",")
            media_type = _safe_image_media_type(
                header[5:].split(";", 1)[0] or "application/octet-stream"
            )
            if "base64" not in header.lower():
                data = urllib.parse.unquote_to_bytes(payload)
                return Response(content = data, media_type = media_type)
            data = _decode_attachment_base64(payload)
            return Response(content = data, media_type = media_type)
        # Adapter stores {data, format}; compare chats store a bare base64 string.
        audio = part.get("audio")
        if isinstance(audio, dict) or (isinstance(audio, str) and audio):
            if isinstance(audio, dict):
                payload = audio.get("data")
                audio_format = audio.get("format")
            else:
                payload = audio.rsplit(",", 1)[-1]
                audio_format = None
            if isinstance(payload, str) and payload:
                data = _decode_attachment_base64(payload)
                media_type = (
                    attachment_content_type
                    if isinstance(attachment_content_type, str)
                    and attachment_content_type.startswith("audio/")
                    else _AUDIO_FORMAT_MEDIA_TYPES.get(
                        str(audio_format or "").lower(), "application/octet-stream"
                    )
                )
                return Response(content = data, media_type = media_type)
        file_data = part.get("data")
        mime_type = str(part.get("mimeType") or attachment_content_type or "")
        mime_type = mime_type.split(";", 1)[0].strip().lower()
        if (
            part.get("type") == "file"
            and isinstance(file_data, str)
            and file_data
            and re.fullmatch(r"video/[a-z0-9.+-]+", mime_type)
        ):
            return Response(content = _decode_attachment_base64(file_data), media_type = mime_type)
        text = part.get("text")
        if isinstance(text, str) and text:
            texts.append(_attachment_body_text(text))
    if texts:
        return Response(content = "\n".join(texts), media_type = "text/plain; charset=utf-8")
    raise HTTPException(status_code = 404, detail = "Attachment has no stored content")


@router.delete("/attachments/{message_id}/{attachment_id}")
def delete_attachment(
    message_id: str,
    attachment_id: str,
    current_subject: str = Depends(get_current_subject),
) -> dict:
    """Remove one attachment from its chat message."""
    from core.inference.tools import drop_attachment_copies

    threads = [chat_message_thread_id(message_id)]
    files = chat_attachment_files(threads)
    try:
        deleted = delete_chat_attachment(message_id, attachment_id)
    except ChatMessageProtectedError as exc:
        raise log_and_http_error(
            exc,
            409,
            safe_curated_detail(exc),
            event = "chat_history.delete_attachment_conflict",
            log = logger,
            headers = _conflict_headers(exc),
        ) from exc
    if not deleted:
        raise HTTPException(status_code = 404, detail = "Attachment not found")
    drop_attachment_copies(files, threads)
    chat_originals.sweep()
    reclaim_free_space()
    return {"ok": True}


def _project_out(project: dict) -> ChatProject:
    from utils.paths.folder_info import git_head_branch, tilde_path

    folder = project.get("workingFolder")
    status = project_working_folder_status(project) if folder else None
    return ChatProject(
        **{
            **project,
            "workingFolderStatus": status,
            "workingFolderDisplay": tilde_path(folder) if folder else None,
            "workingFolderBranch": git_head_branch(folder) if status == "ok" else None,
        }
    )


def _with_workspace(project: dict) -> dict:
    if project.get("rootPath"):
        return project
    try:
        return ensure_chat_project_workspace(project["id"]) or project
    except ProjectWorkspaceUnavailableError as exc:
        logger.warning("chat_history.project_workspace_not_created: %s", exc)
        return project


@router.get("/projects", response_model = ChatProjectListResponse)
def list_projects(
    include_archived: bool = Query(False), current_subject: str = Depends(get_current_subject)
):
    return ChatProjectListResponse(
        projects = [
            _project_out({**_with_workspace(project), "lastActivityAt": project["lastActivityAt"]})
            for project in list_chat_projects(include_archived = include_archived)
        ]
    )


def _project_workspace_unavailable_error(exc: ProjectWorkspaceUnavailableError) -> HTTPException:
    return log_and_http_error(
        exc,
        503,
        str(exc),
        event = "chat_history.project_workspace_unavailable",
        log = logger,
    )


def _require_ui_for_project_skills() -> None:
    if via_api_key_context():
        raise HTTPException(
            status_code = 403, detail = "Changing a project's skills requires a UI session."
        )


def _require_instructions_owner() -> None:
    if not is_owner_context() or via_api_key_context():
        raise HTTPException(
            status_code = 403, detail = "Choose the file in the owner's Studio session."
        )


@router.post("/projects", response_model = ChatProject)
def save_project(payload: ChatProjectCreate, current_subject: str = Depends(get_current_subject)):
    _refuse_system_project(payload.id)
    lease = getattr(payload, "nativePathLease", None)
    server_path = getattr(payload, "serverPath", None)
    linked = lease is not None or server_path is not None
    if linked and not is_owner_context():
        raise HTTPException(status_code = 403, detail = "Only the owner can use a local folder.")
    if payload.instructionsFile:
        _require_instructions_owner()
    if payload.skillChoices and get_chat_project(payload.id) is None:
        _require_ui_for_project_skills()
    try:
        project = payload.model_dump(exclude = {"nativePathLease", "serverPath", "reuseExisting"})
        if not linked:
            ensure_chat_project_workspace(project["id"])
            return _project_out(upsert_chat_project(project))
        if lease is None and get_chat_project(project["id"]) is not None:
            # Lost-reply retry: set the folder first, so a refusal changes nothing.
            set_project_working_folder(
                project["id"], ChatProjectWorkingFolder(serverPath = server_path), current_subject
            )
            return _project_out(upsert_chat_project(project))
        working_folder = (
            _resolve_project_working_folder(lease)
            if lease is not None
            else _resolve_server_working_folder(server_path)
        )
        if payload.reuseExisting:
            existing = find_chat_project_by_working_folder(working_folder[0])
            if existing is not None:
                path, identity = working_folder
                stable_identity = project_working_folder_stable_identity(path, identity)
                # Refresh device:inode too: it is the fallback when the stable probe fails.
                if (
                    stable_identity != existing.get("workingFolderStableIdentity")
                    or existing.get("workingFolderIdentity") != f"{identity[0]}:{identity[1]}"
                ):
                    existing = (
                        set_chat_project_working_folder(existing["id"], path, identity) or existing
                    )
                return _project_out(existing)
        return _project_out(upsert_chat_project(project, working_folder = working_folder))
    except HTTPException:
        raise
    except ProjectWorkingFolderConflictError as exc:
        raise HTTPException(status_code = 409, detail = str(exc)) from exc
    except ProjectWorkspaceUnavailableError as exc:
        raise _project_workspace_unavailable_error(exc) from exc
    except ProjectWorkspaceError as exc:
        # Catch only this path error: the same upsert also opens the database.
        raise log_and_http_error(
            exc,
            500,
            str(ProjectWorkspaceNotCreatedError(exc.path, exc)),
            event = "chat_history.create_project_workspace_failed",
            log = logger,
        ) from exc
    except Exception as exc:
        if not linked:
            raise
        # The grant is spent: HTTPException keeps CORS so the webview does not resend it (#13131).
        raise log_and_http_error(
            exc,
            500,
            "Could not create the project.",
            event = "chat_history.create_project_with_folder_failed",
            log = logger,
        ) from exc


@router.get("/projects/{project_id}", response_model = ChatProject)
def get_project(
    project_id: str,
    current_subject: str = Depends(get_current_subject),
    require_workspace: bool = True,
):
    try:
        project = (
            ensure_chat_project_workspace(project_id)
            if require_workspace
            else get_chat_project(project_id)
        )
    except ProjectWorkspaceUnavailableError as exc:
        raise _project_workspace_unavailable_error(exc) from exc
    if project is None:
        raise HTTPException(
            status_code = 404,
            detail = f"Project {project_id} not found",
        )
    return _project_out(project)


@router.get("/agents-md", response_model = ChatAgentsMd)
def get_agents_md(
    project_id: Optional[str] = Query(None), current_subject: str = Depends(get_current_subject)
):
    from core.agents_md import agents_md_text
    from core.project_instructions import project_instructions_text

    project = get_chat_project(project_id) if project_id else None
    return ChatAgentsMd(
        text = agents_md_text(project),
        projectInstructions = project_instructions_text(project) if project else None,
    )


@router.get("/projects/{project_id}/instructions", response_model = ChatProjectInstructions)
def get_project_instructions(project_id: str, current_subject: str = Depends(get_current_subject)):
    from core.project_instructions import resolve_instructions

    project = get_chat_project(project_id)
    if project is None:
        raise HTTPException(status_code = 404, detail = "Project not found")
    text, from_file, error = resolve_instructions(project)
    return ChatProjectInstructions(
        text = text, source = "file" if from_file else "text", fileError = error
    )


@router.patch(
    "/projects/{project_id}", response_model = ChatProject, dependencies = _NOT_THE_AGENTS_PROJECT
)
def patch_project(
    project_id: str,
    payload: ChatProjectPatch,
    current_subject: str = Depends(get_current_subject),
):
    patch = payload.model_dump(exclude_unset = True)
    for field in (
        "name",
        "archived",
        "sandboxWorkingFolder",
        "skillChoices",
        "folderSkills",
        "memoryMode",
        "createdAt",
        "updatedAt",
    ):
        if field in patch and patch[field] is None:
            raise HTTPException(status_code = 400, detail = f"{field} cannot be null")
    # Sandboxed code can reach loopback keyless; it must not lift its own boundary.
    if "sandboxWorkingFolder" in patch and via_api_key_context():
        raise HTTPException(
            status_code = 403, detail = "The folder sandbox can only be changed from the Unsloth UI."
        )
    if "instructionsFile" in patch:
        _require_instructions_owner()
    if {"skillChoices", "folderSkills"} & patch.keys():
        _require_ui_for_project_skills()
    try:
        project = ensure_chat_project_workspace(project_id)
    except ProjectWorkspaceUnavailableError as exc:
        raise _project_workspace_unavailable_error(exc) from exc
    if project is not None:
        try:
            project = update_chat_project(project_id, patch)
        except ProjectWorkingFolderConflictError as exc:
            raise HTTPException(status_code = 409, detail = str(exc)) from exc
    if project is None:
        raise HTTPException(
            status_code = 404,
            detail = f"Project {project_id} not found",
        )
    return _project_out(project)


def _resolve_project_working_folder(lease: str) -> tuple[str, tuple[int, int]]:
    from core.rag import folder_sync
    from utils.native_path_leases import NativePathLeaseError, verify_native_path_lease

    try:
        grant = verify_native_path_lease(
            lease,
            operation = "link-documents",
            expected_kind = "document-folder",
            expected_path_type = "directory",
        )
        _refuse_reserved_project_folder(os.path.realpath(str(grant.canonical_path)))
        path = folder_sync.validate_folder_path(str(grant.canonical_path))
    except (NativePathLeaseError, ValueError) as exc:
        raise HTTPException(status_code = 400, detail = str(exc)) from exc
    return _checked_project_folder(path)


def _resolve_server_working_folder(server_path: str) -> tuple[str, tuple[int, int]]:
    from core.rag import folder_sync
    from routes.models import _build_browse_allowlist, _resolve_browse_target

    if not policy.server_folder_pick_permitted():
        raise HTTPException(
            status_code = 403,
            detail = (
                "This server only accepts a folder while it is reachable from this computer alone. "
                "Turn off LAN and remote access, then choose the folder again."
            ),
        )
    target = _resolve_browse_target(server_path, _build_browse_allowlist(), exact = True)
    _refuse_reserved_project_folder(os.path.realpath(str(target)))
    try:
        path = folder_sync.validate_folder_path(str(target))
    except ValueError as exc:
        raise HTTPException(status_code = 400, detail = str(exc)) from exc
    return _checked_project_folder(path)


def _refuse_reserved_project_folder(path: str) -> None:
    """Studio's own roots are reserved: they hold every account's data."""
    from core.inference.tools import shared_sandbox_root
    from utils.project_workspace_settings import (
        owner_project_workspaces_roots,
        reserved_project_workspace_roots,
    )
    from utils.paths.path_utils import is_path_within
    from utils.paths.storage_roots import (
        shared_project_workspaces_root,
        shared_tmp_root,
        studio_root,
    )

    # A saved home may hold unrelated repositories, so reserve actual workspaces only.
    for reserved in (
        studio_root(),
        shared_project_workspaces_root(),
        shared_sandbox_root(),
        shared_tmp_root(),
        *reserved_project_workspace_roots(),
    ):
        reserved = os.path.realpath(str(reserved))
        if is_path_within(path, reserved, allow_root = True):
            raise HTTPException(
                status_code = 400,
                detail = "Unsloth's own folders cannot be used as a project folder.",
            )
        if is_path_within(reserved, path):
            raise HTTPException(
                status_code = 400,
                detail = (
                    "This folder contains Unsloth's own data, so it cannot be a project folder. "
                    "Choose a folder inside it instead."
                ),
            )
    # Linking a projects home or its ancestor would expose future project workspaces.
    for home in owner_project_workspaces_roots():
        if is_path_within(os.path.realpath(str(home)), path, allow_root = True):
            raise HTTPException(
                status_code = 400,
                detail = "Unsloth's own folders cannot be used as a project folder.",
            )


def _checked_project_folder(path: str) -> tuple[str, tuple[int, int]]:
    _refuse_reserved_project_folder(path)
    if not os.access(path, os.W_OK):
        raise HTTPException(status_code = 400, detail = "The folder is not writable.")
    st = os.stat(path)
    return path, (st.st_dev, st.st_ino)


@router.get("/device", response_model = StudioDevice)
def get_studio_device(current_subject: str = Depends(get_current_subject)):
    from core.device_name import device_name, device_platform
    return StudioDevice(
        name = device_name() if is_owner_context() else None, platform = device_platform()
    )


@router.get("/project-folder-access", response_model = ChatProjectFolderAccess)
def get_project_folder_access(current_subject: str = Depends(get_current_subject)):
    return ChatProjectFolderAccess(serverPath = policy.server_folder_pick_permitted())


@router.put(
    "/projects/{project_id}/working-folder",
    response_model = ChatProject,
    dependencies = _NOT_THE_AGENTS_PROJECT,
)
def set_project_working_folder(
    project_id: str,
    payload: ChatProjectWorkingFolder,
    current_subject: str = Depends(get_current_subject),
):
    from core.inference import moved_chats

    if not is_owner_context():
        raise HTTPException(status_code = 403, detail = "Only the owner can use a local folder.")
    if get_chat_project(project_id) is None:
        raise HTTPException(status_code = 404, detail = f"Project {project_id} not found")
    try:
        path, identity = (
            _resolve_project_working_folder(payload.native_path_lease)
            if payload.native_path_lease is not None
            else _resolve_server_working_folder(payload.server_path or "")
        )
        moved_chats.bring_edits(project_id, path)
        project = set_chat_project_working_folder(project_id, path, identity)
    except HTTPException:
        raise
    except Exception as exc:
        # HTTPException keeps CORS so the webview does not resend a spent grant (#13131).
        raise log_and_http_error(
            exc,
            500,
            "Could not use the folder.",
            event = "chat_history.project_working_folder_failed",
            log = logger,
        ) from exc
    if project is None:
        raise HTTPException(status_code = 404, detail = f"Project {project_id} not found")
    return _project_out(project)


@router.delete(
    "/projects/{project_id}/working-folder",
    response_model = ChatProject,
    dependencies = _NOT_THE_AGENTS_PROJECT,
)
def clear_project_working_folder(
    project_id: str, current_subject: str = Depends(get_current_subject)
):
    from core.inference import moved_chats

    moved_chats.bring_edits(project_id, None)
    project = set_chat_project_working_folder(project_id, None)
    if project is None:
        raise HTTPException(status_code = 404, detail = f"Project {project_id} not found")
    return _project_out(project)


def _project_files_root(
    project_id: str,
    folder: Optional[int] = None,
    path: str = "",
) -> tuple[str, bool]:
    """Returns (caller's tool folder for the project, or its n-th one while that has path; whether owner chose it)."""
    from core.inference.tools import (
        project_session_id,
        reply_session,
        reply_workdir,
        resolve_sandbox_workdir,
    )
    from storage.studio_db import available_project_working_folder

    project = get_chat_project(project_id)
    if project is None:
        raise HTTPException(status_code = 404, detail = f"Project {project_id} not found")
    session = project_session_id(project_id)
    try:
        if folder is None:
            root = os.path.realpath(resolve_sandbox_workdir(session))
        else:
            root = os.path.realpath(reply_workdir(reply_session(f"{session}@{folder}", path)))
    except ProjectWorkspaceUnavailableError as exc:
        raise _project_workspace_unavailable_error(exc) from exc
    chosen = {known["workingFolder"] for known in project["folders"]}
    chosen.add(available_project_working_folder(project))
    return root, os.path.normcase(root) in {
        os.path.normcase(os.path.realpath(known)) for known in chosen if known
    }


@router.get("/projects/{project_id}/files", response_model = ProjectFileListing)
def list_project_files(
    project_id: str,
    path: str = Query("", max_length = 4096),
    show_hidden: bool = Query(False),
    current_subject: str = Depends(get_current_subject),
):
    """One directory level of the folder the project's tools run in. Paths outside it are 404."""
    from core import project_files
    from core.inference.tools import _INTERNAL_SANDBOX_FILES
    from utils.paths.folder_info import tilde_path

    root, chosen = _project_files_root(project_id)
    try:
        listing = project_files.list_directory(
            root,
            path,
            show_hidden = show_hidden,
            skip_names = frozenset() if chosen else _INTERNAL_SANDBOX_FILES,
        )
    except project_files.ProjectPathError as exc:
        # 404, not 403: the answer must not confirm what exists outside the folder.
        raise HTTPException(status_code = 404, detail = "Folder not found") from exc
    return ProjectFileListing(root = tilde_path(root), chosen = chosen, **listing)


@router.get("/projects/{project_id}/files/search", response_model = ProjectFileSearch)
def search_project_files(
    project_id: str,
    q: str = Query("", max_length = 512),
    limit: int = Query(50),
    show_hidden: bool = Query(False),
    current_subject: str = Depends(get_current_subject),
):
    """Files in the project's folder whose relative path matches q, best match first."""
    from core import project_files
    from core.inference.tools import _INTERNAL_SANDBOX_FILES

    root, chosen = _project_files_root(project_id)
    return ProjectFileSearch(
        **project_files.search_files(
            root,
            q,
            limit,
            show_hidden = show_hidden,
            skip_names = frozenset() if chosen else _INTERNAL_SANDBOX_FILES,
        )
    )


# Anything but an image is a download, so a file never runs as a page.
_PROJECT_FILE_IMAGE_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
    ".avif": "image/avif",
}


@router.get("/projects/{project_id}/files/content")
def read_project_file(
    project_id: str,
    path: str = Query(..., min_length = 1, max_length = 4096),
    folder: Optional[int] = Query(None, ge = 0, le = 999_999),
    current_subject: str = Depends(get_current_subject),
):
    from core import project_files
    from core.inference.tools import _INTERNAL_SANDBOX_FILES

    root, chosen = _project_files_root(project_id, folder, path)
    try:
        handle, size = project_files.open_file(
            root, path, skip_names = frozenset() if chosen else _INTERNAL_SANDBOX_FILES
        )
    except project_files.ProjectPathError as exc:
        raise HTTPException(status_code = 404, detail = "File not found") from exc
    if size > project_files.FILE_MAX_BYTES:
        os.close(handle)
        raise HTTPException(status_code = 413, detail = "The file is too large to open here.")
    name = os.path.basename(path.replace("\\", "/").rstrip("/"))
    media_type = _PROJECT_FILE_IMAGE_TYPES.get(os.path.splitext(name)[1].lower())
    headers = {
        "Cache-Control": "private, no-store",
        "X-Content-Type-Options": "nosniff",
        "Content-Length": str(size),
    }
    if media_type is None:
        media_type = "application/octet-stream"
        ascii_name = name.encode("ascii", "replace").decode("ascii").replace('"', "_")
        headers["Content-Disposition"] = (
            f"attachment; filename=\"{ascii_name}\"; filename*=UTF-8''{quote(name)}"
        )

    def _read():
        # Never past Content-Length: a tool can still append.
        remaining = size
        with os.fdopen(handle, "rb") as opened:
            while remaining > 0:
                chunk = opened.read(min(64 * 1024, remaining))
                if not chunk:
                    return
                remaining -= len(chunk)
                yield chunk

    return StreamingResponse(_read(), media_type = media_type, headers = headers)


@router.get(
    "/projects/{project_id}/changes",
    response_model = ProjectChanges,
    response_model_exclude_unset = True,
)
def get_project_changes(
    project_id: str,
    scope: Literal["uncommitted", "branch"] = "uncommitted",
    counts: bool = False,
    current_subject: str = Depends(get_current_subject),
):
    """Changed files when the project's folder is the root of a git repository."""
    import subprocess

    from core import project_files

    root, _ = _project_files_root(project_id)
    try:
        return ProjectChanges(**project_files.git_changes(root, scope, counts))
    except subprocess.TimeoutExpired as exc:
        raise HTTPException(status_code = 503, detail = "Git took too long to answer.") from exc


@router.get("/projects/{project_id}/changes/diff", response_model = ProjectFileDiff)
def get_project_file_diff(
    project_id: str,
    path: str = Query(..., min_length = 1, max_length = 4096),
    scope: Literal["uncommitted", "branch"] = "uncommitted",
    current_subject: str = Depends(get_current_subject),
):
    import subprocess

    from core import project_files
    from core.inference.tools import _INTERNAL_SANDBOX_FILES

    root, chosen = _project_files_root(project_id)
    skip_names = frozenset() if chosen else _INTERNAL_SANDBOX_FILES
    try:
        return ProjectFileDiff(**project_files.git_file_diff(root, path, skip_names, scope))
    except project_files.ProjectPathError as exc:
        raise HTTPException(status_code = 404, detail = "File not found") from exc
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise HTTPException(status_code = 503, detail = "Git could not read this change.") from exc


def _delete_project_rag_sources(project_id: str) -> None:
    from storage import rag_db
    from core.rag import folder_sync, store as rag_store

    scope = rag_store.project_scope(project_id)
    # Project ids are reusable; retiring a recreated scope would disable its RAG for good.
    with folder_sync.scope_lock(scope):
        owned = folder_sync.linked_folder_ids(scope)
        if get_chat_project(project_id) is not None:
            return
        # Retire rows only after a recheck: retired rows block create_folder for good.
        folder_sync.retire_scope(scope, owned, rows = False)
        if get_chat_project(project_id) is not None:
            folder_sync.unretire_scope(scope)
            return
        folder_sync.retire_scope(scope, owned)
        if rag_db.rag_available():
            folder_sync.delete_retired_scope(scope)


@router.delete(
    "/projects/{project_id}",
    response_model = ChatProjectDeleted,
    dependencies = _NOT_THE_AGENTS_PROJECT,
)
async def delete_project(
    project_id: str,
    request: Request,
    delete_files: bool = Query(False),
    current_subject: str = Depends(get_current_subject),
):
    from starlette.concurrency import run_in_threadpool

    from core.inference.tools import drop_attachment_copies, project_session_id

    # Rows first, files last: a member chat's tool may still be running in the workspace.
    cutoff = _archive_cutoff()
    files = await run_in_threadpool(chat_attachment_files, [project_session_id(project_id)])
    try:
        project = await run_in_threadpool(
            lambda: delete_chat_project(project_id, delete_files = False)
        )
    except Exception:
        try:
            if await run_in_threadpool(get_chat_project, project_id) is None:
                await run_in_threadpool(_delete_project_rag_sources, project_id)
        except Exception:  # noqa: BLE001 - preserve the original deletion error
            logger.warning(
                "failed to delete RAG sources for committed project %s", project_id, exc_info = True
            )
        raise
    if project is None:
        raise HTTPException(
            status_code = 404,
            detail = f"Project {project_id} not found",
        )
    member_ids = list(project.get("memberIds") or [])
    _cancel_research_runs(request, list(project.get("activeResearchRunIds") or []))
    _cancel_chat_generation_runs(
        request,
        list(project.get("activeChatGenerationRunIds") or []),
    )
    _cancel_active_generations(member_ids)
    try:
        await run_in_threadpool(_delete_project_rag_sources, project_id)
    except Exception:  # noqa: BLE001 - source cleanup must not block project deletion
        logger.warning("failed to delete RAG sources for project %s", project_id, exc_info = True)
    await run_in_threadpool(_remove_thread_rag_data, member_ids, cutoff = cutoff)
    await run_in_threadpool(_forget_claude_agent_sessions, member_ids)
    await run_in_threadpool(_forget_prompts, member_ids)
    await run_in_threadpool(chat_originals.sweep)
    await run_in_threadpool(reclaim_free_space)
    if project.get("sandboxPath"):
        from core.inference.tools import (
            finish_workspace_delete_when_idle,
            forget_orphaned_project,
            forget_orphaned_project_if_gone,
            live_project_owns,
            record_orphaned_project,
            wait_for_sessions_idle,
        )
        from storage.studio_db import (
            delete_project_workspace,
            sandbox_is_referenced_elsewhere,
        )

        # Cancel only asks; a running call may still use the cwd.
        shared = project_session_id(project_id)
        idle = (
            await run_in_threadpool(wait_for_sessions_idle, [shared, *member_ids])
            if delete_files
            else True
        )
        # A surviving fork may still show the shared workspace's files.
        referenced = await run_in_threadpool(sandbox_is_referenced_elsewhere, shared, None)
        # A project with this id may have been recreated and be writing there now.
        recreated = await run_in_threadpool(get_chat_project, project_id) is not None
        if not delete_files:
            # Files stay; record the workspace, since forks still name the session.
            await run_in_threadpool(
                record_orphaned_project,
                project_id,
                project["sandboxPath"],
                False,
                project.get("rootPath"),
            )
        elif recreated:
            logger.warning(
                "Kept project workspace %s: a project was created with that id",
                project_id,
            )
        elif not idle:
            # Never remove a live tool call's cwd; the record lets a later delete collect it.
            logger.warning(
                "Kept project workspace %s: a tool call was still running in it",
                project_id,
            )
        elif referenced:
            logger.info(
                "Kept project workspace %s: a surviving chat still shows its files",
                project_id,
            )
        if delete_files and idle and not referenced and not recreated:
            # Record first: the delete can fail partway, and the row knowing this location is gone.
            await run_in_threadpool(
                record_orphaned_project,
                project_id,
                project["sandboxPath"],
                True,
                project.get("rootPath"),
            )
            # Recheck: a project created during the await resolves to this same path.
            if await run_in_threadpool(get_chat_project, project_id) is not None:
                logger.warning(
                    "Kept project workspace %s: a project was created with that id",
                    project_id,
                )
                # Forget only if the new row covers these folders, else the old ones are stranded.
                if await run_in_threadpool(
                    live_project_owns,
                    project_id,
                    project["sandboxPath"],
                    project.get("rootPath"),
                ):
                    await run_in_threadpool(forget_orphaned_project, project_id)
            else:
                await run_in_threadpool(delete_project_workspace, project)
                await run_in_threadpool(
                    forget_orphaned_project_if_gone,
                    project_id,
                    project["sandboxPath"],
                    project.get("rootPath"),
                )
        elif delete_files and not recreated:
            await run_in_threadpool(
                record_orphaned_project,
                project_id,
                project["sandboxPath"],
                True,
                project.get("rootPath"),
            )
            if not idle:
                # Schedule the delete now: a later delete that would collect it may never happen.
                finish_workspace_delete_when_idle(project_id)
    await run_in_threadpool(drop_attachment_copies, files, deleted_project = project)
    # Member chats keep pre-join sandboxes, and these member ids are the only record of them.
    _, sandboxes_kept = await _remove_sandboxes(member_ids, delete_files)
    return ChatProjectDeleted(**project, sandboxes_kept = sandboxes_kept)


_MESSAGE_JSON = TypeAdapter(ChatMessage)
_KEY_JSON = TypeAdapter(str)
_REVISIONS_JSON = TypeAdapter(dict[str, str])


def _append_messages_json(parts: list[bytes], messages: list[ChatMessage]) -> None:
    parts.append(b"[")
    for i, message in enumerate(messages):
        if i:
            parts.append(b",")
        content = message.content
        if not isinstance(content, StoredJson):
            parts.append(_MESSAGE_JSON.dump_json(message, by_alias = True))
            continue
        # Only strings and nulls precede it, with quotes escaped: the first match is the field.
        around = _MESSAGE_JSON.dump_json(
            message.model_copy(update = {"content": None}), by_alias = True
        )
        before, after = around.split(b',"content":null,', 1)
        parts += [before, b',"content":', content.encode(), b",", after]
    parts.append(b"]")


def _json_response(parts: list[bytes]) -> Response:
    # Dumped per message off-loop: FastAPI's one-call serialization stalls the event loop.
    return Response(content = b"".join(parts), media_type = "application/json")


def _agent_session(thread: Optional[dict]) -> Optional[str]:
    from core.inference.tools import project_session_id
    if not thread or not thread.get("projectId") or not thread_system_project(thread["id"]):
        return None
    return project_session_id(thread["projectId"])


def _shown_message(message: dict, agent_session: Optional[str]) -> dict:
    if not agent_session:
        return message
    if isinstance(message["content"], StoredJson):
        message = {**message, "content": json.loads(message["content"])}
    return chat_display.card_message(message, agent_session)


def _shown_messages(rows: list[dict], agent_session: Optional[str]) -> list[ChatMessage]:
    return [ChatMessage(**_shown_message(row, agent_session)) for row in rows]


def _messages_response(parts: list[bytes], source: str, revision: int) -> Response:
    response = _json_response(parts)
    response.headers[CHAT_REVISION_HEADER] = str(revision)
    response.headers[CHAT_SOURCE_HEADER] = source
    return response


@router.get("/threads/{thread_id}/messages", response_model = ChatMessageListResponse)
def get_thread_messages(
    thread_id: str,
    page_bytes: Optional[int] = Query(default = None, alias = "pageBytes", ge = 1),
    after: Optional[str] = None,
    current_subject: str = Depends(get_current_subject),
):
    thread = get_chat_thread(thread_id)
    if thread is None:
        raise HTTPException(status_code = 404, detail = f"Thread {thread_id} not found")
    if page_bytes is not None:
        # Old tabs ask with `after` here; ignoring it would make them ask forever.
        return _messages_page(thread, after, page_bytes)
    # Read first so a concurrent write can only cause an extra read.
    source = chat_revision_source()
    revision = get_chat_history_revisions([thread_id])[1][thread_id]
    parts = [b'{"messages":']
    _append_messages_json(
        parts, _shown_messages(list_chat_messages(thread_id), _agent_session(thread))
    )
    parts.append(b"}")
    return _messages_response(parts, source, revision)


def _messages_page(thread: dict, after: Optional[str], page_bytes: int) -> Response:
    source = chat_revision_source()
    page = list_chat_messages_page(thread["id"], after, page_bytes)
    parts = [b'{"messages":']
    _append_messages_json(parts, _shown_messages(page.messages, _agent_session(thread)))
    parts.append(b"," + json.dumps({"digests": page.digests, "more": page.more}).encode()[1:])
    response = _messages_response(parts, source, page.revision)
    if page.more:
        response.headers[CHAT_AFTER_HEADER] = quote(page.messages[-1]["id"], safe = "")
    return response


class ChatMessagesAfterRequest(BaseModel):
    after: str
    pageBytes: int = Field(ge = 1)


# Not a query of the GET: on Desktop every new address costs a preflight.
@router.post("/threads/{thread_id}/messages:after")
def get_thread_messages_after(
    thread_id: str,
    payload: ChatMessagesAfterRequest,
    current_subject: str = Depends(get_current_subject),
):
    """The pages after the first one, as GET answers with pageBytes."""
    thread = get_chat_thread(thread_id)
    if thread is None:
        raise HTTPException(status_code = 404, detail = f"Thread {thread_id} not found")
    return _messages_page(thread, payload.after, payload.pageBytes)


class ChatMessagesChangedRequest(BaseModel):
    known: dict[str, str]
    pageBytes: int = Field(ge = 1)


@router.post("/threads/{thread_id}/messages:changed")
def get_thread_messages_changed(
    thread_id: str,
    payload: ChatMessagesChangedRequest,
    current_subject: str = Depends(get_current_subject),
):
    """For a client that holds most of a long chat: only what it does not have, and the order of all."""
    thread = get_chat_thread(thread_id)
    if thread is None:
        raise HTTPException(status_code = 404, detail = f"Thread {thread_id} not found")
    session = _agent_session(thread)
    source = chat_revision_source()
    page = list_chat_messages_changed(thread_id, payload.known, payload.pageBytes)
    parts = [b'{"messages":']
    _append_messages_json(parts, _shown_messages(page.messages, session))
    rest = {"digests": page.digests, "ids": page.ids, "more": page.more}
    parts.append(b"," + json.dumps(rest).encode()[1:])
    return _messages_response(parts, source, page.revision)


class ChatMessageDeltaRequest(BaseModel):
    view: Optional[Literal["display"]] = None
    known: dict[str, str] = Field(default_factory = dict, max_length = 200_000)


class ChatMessageDeltaResponse(BaseModel):
    ids: list[str]
    messages: list[ChatMessage]
    digests: dict[str, str]


@router.post("/threads/{thread_id}/messages:delta", response_model = ChatMessageDeltaResponse)
def delta_thread_messages(
    thread_id: str,
    payload: ChatMessageDeltaRequest,
    current_subject: str = Depends(get_current_subject),
):
    """Every message id in order, but only the messages missing from `known`, with digests."""
    thread = get_chat_thread(thread_id)
    if thread is None:
        raise HTTPException(status_code = 404, detail = f"Thread {thread_id} not found")
    source = chat_revision_source()
    revision = get_chat_history_revisions([thread_id])[1][thread_id]
    session = _agent_session(thread)
    display = payload.view == "display" and session is not None
    held: dict[str, bytes] = {}

    def have(message_id: str, digest: str) -> bool:
        encoded = chat_display.DISPLAY_ROWS.get(message_id, digest)
        if encoded is not None:
            held[message_id] = encoded
        return encoded is not None

    ids, changed, digests = list_chat_message_changes(
        thread_id,
        payload.known,
        tag = chat_display.DIGEST_TAG if display else "",
        have = have if display else None,
    )
    for row in changed:
        row = _shown_message(row, session)
        if display:
            row = chat_display.trimmed_message(row)
        encoded = _MESSAGE_JSON.dump_json(ChatMessage(**row), by_alias = True)
        if display:
            chat_display.DISPLAY_ROWS.put(row["id"], digests[row["id"]], encoded)
        held[row["id"]] = encoded
    parts = [b'{"ids":', json.dumps(ids).encode(), b',"messages":[']
    parts.append(b",".join(held[message_id] for message_id in ids if message_id in held))
    parts.extend([b'],"digests":', json.dumps(digests).encode(), b"}"])
    return _messages_response(parts, source, revision)


# Must match extractText in use-chat-search-index.ts.
_SEARCH_PART_TYPES = frozenset(("text", "reasoning", "thinking", "tool-call", "source"))
_PASTED_TEXT_PREFIX = "<pasted_text name="
_ANNOTATIONS_PREFIX = '<document_annotations file="'


def _annotation_requests(text: Any) -> Iterator[str]:
    if not isinstance(text, str) or not text.startswith(_ANNOTATIONS_PREFIX):
        return
    start, end = text.find("\n["), text.rfind("]")
    if start < 0 or end < start:
        return
    try:
        items = json.loads(text[start + 1 : end + 1], parse_constant = _reject_json_constant)
    except (ValueError, RecursionError):
        return
    for item in items:
        if not isinstance(item, dict) or not isinstance(item.get("selection"), str):
            continue
        request = item.get("request")
        if isinstance(request, str) and request.strip():
            yield request


def _search_view_attachment_part(part: Any) -> bool:
    """Malformed parts are kept so the search index fails on them as with the full view."""
    if not isinstance(part, dict):
        return True
    if part.get("type") != "text" or "text" not in part:
        return False
    text = part["text"]
    return not isinstance(text, str) or text.startswith(_PASTED_TEXT_PREFIX)


# Mirrors searchableText; ASCII because JavaScript's /i never folds non-ASCII onto ASCII.
_SEARCH_SKIPPED_KEY = re.compile(r"b64|base64|^(?:images?|audio|video)\Z", re.IGNORECASE | re.ASCII)
_MCP_IMAGES_MARKER = "\n__MCP_IMAGES__:"
_IMAGES_MARKER = "\n__IMAGES__:"


def _reject_json_constant(name: str) -> Any:
    raise ValueError(name)


def _split_mcp_images(text: str) -> str:
    """splitMcpImages: only a valid image envelope after the last marker is cut."""
    at = text.rfind(_MCP_IMAGES_MARKER)
    if at == -1:
        return text
    try:
        # parse_int: JSON.parse takes integers past Python's digit limit.
        images = json.loads(
            text[at + len(_MCP_IMAGES_MARKER) :],
            parse_constant = _reject_json_constant,
            parse_int = float,
        )
    except ValueError:
        return text
    valid = (
        isinstance(images, list)
        and len(images) > 0
        and all(
            isinstance(image, dict)
            and isinstance(image.get("data"), str)
            and isinstance(image.get("mimeType"), str)
            for image in images
        )
    )
    return text[:at] if valid else text


# JavaScript's \s, which differs from Python's.
_JS_SPACE = "\t\n\v\f\r \u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000\ufeff"
_DATA_URL = re.compile(f"data:[^;,{_JS_SPACE}]+;base64,[A-Za-z0-9+/=]+")


def _searchable_string(text: str) -> str:
    """Mirrors searchableText, minus stripBase64Runs, which is far slower in Python."""
    text = _split_mcp_images(text)
    at = text.find(_IMAGES_MARKER)
    if at != -1:
        text = text[:at]
    return _DATA_URL.sub(" ", text)


def _search_view_string(text: str) -> str:
    try:
        cut = _searchable_string(text)
        # The cut is sent only if the browser would read it back unchanged.
        stable = _searchable_string(cut) == cut
    except RecursionError:
        # JSON.parse may still read nesting this deep, so leave the string to the browser.
        return text
    return cut if stable else text


def _is_widget_result(value: dict, tool_name: Any) -> bool:
    """isMcpUiToolResult."""
    ui = value.get("ui")
    return (
        isinstance(tool_name, str)
        and tool_name.startswith("mcp__")
        and isinstance(value.get("text"), str)
        and isinstance(ui, dict)
        and isinstance(ui.get("resourceUri"), str)
    )


def _search_view_value(
    value: Any,
    depth: int = 0,
    tool_name: Any = None,
) -> Any:
    if isinstance(value, str):
        return _search_view_string(value)
    if value is None or depth > 4:
        return None
    if isinstance(value, list):
        return [_search_view_value(v, depth + 1) for v in value]
    if isinstance(value, dict):
        if depth == 0 and _is_widget_result(value, tool_name):
            return {"text": _search_view_string(value["text"])}
        return {
            k: _search_view_value(v, depth + 1)
            for k, v in value.items()
            if not _SEARCH_SKIPPED_KEY.search(k)
        }
    return value


def _search_view_tool_call(part: dict) -> dict:
    out = {key: part[key] for key in ("type", "toolName", "provenance") if key in part}
    if isinstance(part.get("argsText"), str):
        out["argsText"] = _search_view_string(part["argsText"])
    elif "args" in part:
        out["args"] = _search_view_value(part["args"])
    if "result" in part:
        out["result"] = _search_view_value(part["result"], 0, part.get("toolName"))
    return out


def _search_view_message(message: dict) -> dict:
    out = {
        key: message[key]
        for key in ("id", "threadId", "parentId", "role", "createdAt")
        if key in message
    }
    if "content" in message:
        content = message["content"]
        if isinstance(content, list):
            content = [
                _search_view_tool_call(part) if part["type"] == "tool-call" else part
                for part in content
                if isinstance(part, dict)
                and isinstance(part.get("type"), str)
                and part["type"] in _SEARCH_PART_TYPES
            ]
        out["content"] = content
    attachments = message.get("attachments")
    if isinstance(attachments, list):
        kept = []
        for attachment in attachments:
            if not isinstance(attachment, dict) or not isinstance(attachment.get("content"), list):
                kept.append(attachment)
                continue
            parts = []
            for part in attachment["content"]:
                if _search_view_attachment_part(part):
                    parts.append(part)
                elif part.get("type") == "text" and isinstance(out.get("content", []), list):
                    for request in _annotation_requests(part.get("text")):
                        out.setdefault("content", []).append({"type": "text", "text": request})
            if parts:
                kept.append({"content": parts})
        attachments = kept
    if attachments is not None:
        out["attachments"] = attachments
    return out


@router.post("/messages:batch", response_model = ChatMessagesBatchResponse)
def batch_thread_messages(
    payload: ChatMessagesBatchRequest, current_subject: str = Depends(get_current_subject)
):
    """One round-trip per sidebar/search rebuild instead of N. Unknown thread ids return empty lists.

    With knownRevisions the answer also has "revisions" (of the threads that exist), and threads still
    at their known revision have no list."""
    search_view = payload.view == "search"
    thread_ids = payload.threadIds
    changed = None
    if payload.knownRevisions is None:
        messages = list_chat_messages_for_threads(thread_ids, include_metadata = not search_view)
    else:
        changed = list_changed_chat_messages_for_threads(
            thread_ids,
            payload.knownRevisions,
            include_metadata = not search_view,
            max_bytes = payload.pageBytes,
            after = payload.after,
        )
        thread_ids, messages = changed.changed, changed.messages
    by_thread: dict[str, list[ChatMessage]] = {tid: [] for tid in thread_ids}
    for m in messages:
        tid = m["threadId"]
        if tid in by_thread:
            by_thread[tid].append(ChatMessage(**(_search_view_message(m) if search_view else m)))
    parts = [b'{"messagesByThreadId":{']
    for i, (tid, messages) in enumerate(by_thread.items()):
        if i:
            parts.append(b",")
        parts.append(_KEY_JSON.dump_json(tid))
        parts.append(b":")
        _append_messages_json(parts, messages)
    parts.append(b"}")
    if changed is not None:
        parts.append(b',"revisions":')
        parts.append(_REVISIONS_JSON.dump_json(changed.revisions))
    if changed is not None and payload.pageBytes is not None:
        rest = {"rest": changed.rest, "after": changed.after}
        parts.append(b"," + json.dumps(rest).encode()[1:-1])
    parts.append(b"}")
    return _json_response(parts)


_BASE64_RUN = re.compile(r"(?<![A-Za-z0-9+/])[A-Za-z0-9+/]{120,}={0,2}")
_ACCENTS = re.compile("[\u0300-\u036f]")
_PASTED_TEXT_CLOSING = "\n</pasted_text>"


def _fold_search_text(text: str) -> str:
    """foldSearchText in search-match.ts."""
    if text.isascii():
        return text.lower()
    text = _ACCENTS.sub("", unicodedata.normalize("NFKD", text))
    return unicodedata.normalize("NFC", text).lower()


def _searchable_value_strings(
    value: Any,
    depth: int = 0,
    tool_name: Any = None,
) -> Iterator[str]:
    if isinstance(value, str):
        try:
            value = _searchable_string(value)
        except RecursionError:
            pass
        yield _BASE64_RUN.sub(" ", value)
    elif depth > 4:
        return
    elif isinstance(value, list):
        for item in value:
            yield from _searchable_value_strings(item, depth + 1)
    elif isinstance(value, dict):
        if depth == 0 and _is_widget_result(value, tool_name):
            value = {"text": value["text"]}
        for key, item in value.items():
            if not _SEARCH_SKIPPED_KEY.search(key):
                yield from _searchable_value_strings(item, depth + 1)


def _tool_call_strings(part: dict) -> Iterator[Any]:
    name = part.get("toolName")
    yield name
    provenance = part.get("provenance")
    server = provenance.get("mcp_server") if isinstance(provenance, dict) else None
    if server and isinstance(server, str):
        yield server
        if isinstance(name, str) and name.startswith("mcp__") and name.find("__", 5) > 5:
            yield "\u00b7"
            yield provenance.get("mcp_tool")
    args = part.get("argsText")
    yield from _searchable_value_strings(args if isinstance(args, str) else part.get("args"))
    yield from _searchable_value_strings(part.get("result"), 0, name)


def _searchable_strings(content: Any, attachments: Any) -> Iterator[Any]:
    """extractText in use-chat-search-index.ts, in no particular order."""
    for attachment in attachments if isinstance(attachments, list) else ():
        parts = attachment.get("content") if isinstance(attachment, dict) else None
        for part in parts if isinstance(parts, list) else ():
            if isinstance(part, dict) and part.get("type") == "text":
                text = part.get("text")
                if isinstance(text, str) and text.startswith(_PASTED_TEXT_PREFIX):
                    yield text[max(text.find("\n"), 0) :].removesuffix(_PASTED_TEXT_CLOSING)
                else:
                    yield from _annotation_requests(text)
    for part in content if isinstance(content, list) else ():
        kind = part.get("type") if isinstance(part, dict) else None
        if kind in ("text", "reasoning"):
            yield part.get("text")
        elif kind == "thinking":
            thinking = part.get("thinking")
            yield thinking if isinstance(thinking, str) else part.get("text")
        elif kind == "tool-call":
            yield from _tool_call_strings(part)
        elif kind == "source":
            yield part.get("title")
            yield part.get("url")


def _searchable_text(content: Any, attachments: Any) -> str:
    strings = _searchable_strings(content, attachments)
    return _fold_search_text("\n".join(text for text in strings if isinstance(text, str)))


_SEARCH_DISCONNECT_POLL_S = 0.1


@router.post("/messages:search", response_model = ChatMessagesSearchResponse)
async def search_messages(
    payload: ChatMessagesSearchRequest,
    request: Request,
    current_subject: str = Depends(get_current_subject),
):
    """Which unarchived chats hold each term, without message bodies."""
    stop = threading.Event()
    search = asyncio.create_task(
        run_in_threadpool(
            find_terms_in_chats,
            payload.terms,
            _searchable_text,
            (_PASTED_TEXT_PREFIX, _ANNOTATIONS_PREFIX),
            stop.is_set,
            payload.threadIds,
        )
    )
    try:
        while not (await asyncio.wait({search}, timeout = _SEARCH_DISCONNECT_POLL_S))[0]:
            if await request.is_disconnected():
                raise HTTPException(status_code = 499, detail = "Client closed request")
        return ChatMessagesSearchResponse(
            matches = [
                ChatTermMatches(userThreadIds = user, otherThreadIds = other)
                for user, other in search.result()
            ]
        )
    finally:
        stop.set()
        search.add_done_callback(lambda done: None if done.cancelled() else done.exception())


@router.post("/messages:counts", response_model = ChatMessageCountsResponse)
def count_thread_messages(
    payload: ChatMessagesBatchRequest, current_subject: str = Depends(get_current_subject)
):
    """Per-thread message counts, without message bodies."""
    return ChatMessageCountsResponse(
        countsByThreadId = count_chat_messages_for_threads(payload.threadIds)
    )


@router.get("/threads/{thread_id}/messages/{message_id}", response_model = ChatMessage)
def get_thread_message(
    thread_id: str,
    message_id: str,
    current_subject: str = Depends(get_current_subject),
):
    thread = get_chat_thread(thread_id)
    if thread is None:
        raise HTTPException(status_code = 404, detail = f"Thread {thread_id} not found")
    message = get_chat_message(thread_id, message_id)
    if message is None:
        raise HTTPException(status_code = 404, detail = f"Message {message_id} not found")
    return ChatMessage(**_shown_message(message, _agent_session(thread)))


@router.get("/threads/{thread_id}/messages/{message_id}/tool-results/{tool_call_id}")
def get_thread_tool_result(
    thread_id: str,
    message_id: str,
    tool_call_id: str,
    current_subject: str = Depends(get_current_subject),
):
    message = get_chat_message(thread_id, message_id)
    if message is not None:
        message = _shown_message(message, _agent_session(get_chat_thread(thread_id)))
    found = chat_display.tool_result(message, tool_call_id) if message is not None else None
    if found is None:
        raise HTTPException(status_code = 404, detail = "Tool result not found")
    return _json_response([b'{"result":', json.dumps(found[0], ensure_ascii = False).encode(), b"}"])


@router.put("/threads/{thread_id}/messages/{message_id}", response_model = ChatMessage)
def save_thread_message(
    thread_id: str,
    message_id: str,
    payload: ChatMessage,
    allow_generation_edit: Annotated[bool, Query(alias = "allowGenerationEdit")] = False,
    current_subject: str = Depends(get_current_subject),
    response: Response = None,
):
    if thread_id != payload.threadId or message_id != payload.id:
        raise HTTPException(status_code = 400, detail = "Message id mismatch")
    if get_chat_thread(thread_id) is None:
        raise HTTPException(status_code = 404, detail = f"Thread {thread_id} not found")
    _refuse_system_thread(thread_id)
    first_save = not chat_thread_has_messages(thread_id)
    try:
        with chat_revision_probe(thread_id) as probe:
            saved = upsert_chat_message(
                payload.model_dump(), allow_generation_edit = allow_generation_edit
            )
    except sqlite3.IntegrityError as exc:
        if get_chat_thread(thread_id) is None:
            raise _missing_thread_error(thread_id) from exc
        raise
    except (ChatMessageConflictError, ChatMessageProtectedError) as exc:
        raise log_and_http_error(
            exc,
            409,
            safe_curated_detail(exc),
            event = "chat_history.save_message_conflict",
            log = logger,
            headers = _conflict_headers(exc),
        ) from exc
    if first_save:
        temporary_media.release(thread_id)
    chat_originals.sweep()
    _set_revision_header(response, probe)
    return ChatMessage(**saved)


# The only characters json.decoder skips between tokens.
_JSON_WS = re.compile(r"[ \t\n\r]*")
_JSON_DECODER = json.JSONDecoder()
_SPLIT_JSON_MIN_BYTES = 1 << 20
_SPLIT_JSON_MAX_DEPTH = 200
_SPLIT_JSON_FALLBACK = object()


def _json_depth_within(value: Any, limit: int) -> bool:
    stack = [(value, 1)]
    while stack:
        node, depth = stack.pop()
        if depth > limit:
            return False
        children = node.values() if isinstance(node, dict) else node
        for child in children:
            if isinstance(child, (dict, list)):
                stack.append((child, depth + 1))
    return True


def _split_json_array(s: str, idx: int) -> tuple[list, int]:
    scan, ws = _JSON_DECODER.scan_once, _JSON_WS.match
    items: list = []
    idx = ws(s, idx + 1).end()
    if s[idx : idx + 1] == "]":
        return items, idx + 1
    while True:
        # One decoder call per element, so the GIL is released between elements.
        item, idx = scan(s, idx)
        items.append(item)
        idx = ws(s, idx).end()
        char = s[idx : idx + 1]
        if char == "]":
            return items, idx + 1
        if char != ",":
            raise ValueError("not a JSON array")
        idx = ws(s, idx + 1).end()


def _split_json_loads(body: bytes) -> Any:
    """json.loads for a top-level object, decoding its arrays per element; otherwise returns the fallback marker."""
    try:
        s = body.decode(json.detect_encoding(body), "surrogatepass")
        scan, ws = _JSON_DECODER.scan_once, _JSON_WS.match
        idx = ws(s, 0).end()
        if s[idx : idx + 1] != "{":
            return _SPLIT_JSON_FALLBACK
        obj: dict = {}
        idx = ws(s, idx + 1).end()
        if s[idx : idx + 1] == "}":
            idx += 1
        else:
            while True:
                if s[idx : idx + 1] != '"':
                    return _SPLIT_JSON_FALLBACK
                key, idx = scan(s, idx)
                idx = ws(s, idx).end()
                if s[idx : idx + 1] != ":":
                    return _SPLIT_JSON_FALLBACK
                idx = ws(s, idx + 1).end()
                if s[idx : idx + 1] == "[":
                    value, idx = _split_json_array(s, idx)
                else:
                    value, idx = scan(s, idx)
                obj[key] = value
                idx = ws(s, idx).end()
                char = s[idx : idx + 1]
                idx += 1
                if char == "}":
                    break
                if char != ",":
                    return _SPLIT_JSON_FALLBACK
                idx = ws(s, idx).end()
        if ws(s, idx).end() != len(s) or not _json_depth_within(obj, _SPLIT_JSON_MAX_DEPTH):
            return _SPLIT_JSON_FALLBACK
        return obj
    except Exception:
        return _SPLIT_JSON_FALLBACK


class _OffLoopJSONRequest(Request):
    async def json(self) -> Any:
        if not hasattr(self, "_json"):
            body = await self.body()
            value = _SPLIT_JSON_FALLBACK
            if len(body) >= _SPLIT_JSON_MIN_BYTES:
                value = await run_in_threadpool(_split_json_loads, body)
            self._json = json.loads(body) if value is _SPLIT_JSON_FALLBACK else value
        return self._json


class _OffLoopJSONRoute(APIRoute):
    """FastAPI decodes JSON on the event loop holding the GIL, stalling streams."""

    def get_route_handler(self):
        handler = super().get_route_handler()

        async def off_loop_json_handler(request: Request) -> Response:
            return await handler(_OffLoopJSONRequest(request.scope, request.receive))

        return off_loop_json_handler


def replace_thread_messages(
    thread_id: str,
    payload: ChatMessageSyncRequest,
    echo_messages: Annotated[bool, Query(alias = "echoMessages")] = True,
    current_subject: str = Depends(get_current_subject),
    response: Response = None,
):
    from core.inference.tools import drop_attachment_copies

    mismatched_ids = [message.id for message in payload.messages if message.threadId != thread_id]
    if mismatched_ids:
        preview = ", ".join(mismatched_ids[:5])
        suffix = "" if len(mismatched_ids) <= 5 else f" (+{len(mismatched_ids) - 5} more)"
        raise HTTPException(
            status_code = 400,
            detail = f"Message threadId mismatch: {preview}{suffix}",
        )
    if get_chat_thread(thread_id) is None:
        raise HTTPException(status_code = 404, detail = f"Thread {thread_id} not found")
    _refuse_system_thread(thread_id)
    messages = [message.model_dump() for message in payload.messages]
    first_save = not chat_thread_has_messages(thread_id)
    files = chat_attachment_files([thread_id]) if payload.pruneMissing else set()
    try:
        with chat_revision_probe(thread_id) as probe:
            synced = sync_chat_messages(
                thread_id,
                messages,
                prune_missing = payload.pruneMissing,
                deleted_message_ids = payload.deletedMessageIds,
                stored_message_ids = payload.storedMessageIds,
                return_rows = echo_messages,
            )
    except sqlite3.IntegrityError as exc:
        if get_chat_thread(thread_id) is None:
            raise _missing_thread_error(thread_id) from exc
        raise
    except (
        ChatMessageConflictError,
        ChatMessageProtectedError,
        ChatMessagesMissingError,
    ) as exc:
        raise log_and_http_error(
            exc,
            409,
            safe_curated_detail(exc),
            event = "chat_history.replace_messages_conflict",
            log = logger,
            headers = _conflict_headers(exc),
        ) from exc
    if first_save:
        temporary_media.release(thread_id)
    if files:
        drop_attachment_copies(files - chat_attachment_files([thread_id]), [thread_id])
    chat_originals.sweep()
    _set_revision_header(response, probe)
    return ChatMessageListResponse(messages = [ChatMessage(**m) for m in synced or ()])


router.add_api_route(
    "/threads/{thread_id}/messages",
    replace_thread_messages,
    methods = ["PUT"],
    response_model = ChatMessageListResponse,
    route_class_override = _OffLoopJSONRoute,
)


@router.get("/count", response_model = ChatCountResponse)
def count_threads(current_subject: str = Depends(get_current_subject)):
    return ChatCountResponse(count = count_chat_threads())


@router.get("/import-ledger", response_model = ChatImportLedgerResponse)
def get_import_ledger(current_subject: str = Depends(get_current_subject)):
    """Legacy-Dexie import ledger: legacy thread ids already copied into chat tables.

    The frontend checks this on tab open to decide whether to re-run the Dexie -> studio.db import.
    """
    return ChatImportLedgerResponse(threadIds = list_chat_legacy_imports())


@router.post("/import-ledger", response_model = ChatImportLedgerRecordResponse)
def record_import_ledger(
    payload: ChatImportLedgerRecordRequest, current_subject: str = Depends(get_current_subject)
):
    """Mark each legacy thread id as imported. Idempotent."""
    accepted, inserted = upsert_chat_legacy_imports(payload.threadIds)
    return ChatImportLedgerRecordResponse(accepted = accepted, inserted = inserted)


def _snapshot_chat_images() -> Optional[set[str]]:
    from core.inference.search_images import snapshot_and_fence_registrations
    from storage.studio_db import system_project_image_ids

    snapshot = snapshot_and_fence_registrations()
    # The clear keeps the agent's conversations, and so the images they show.
    return None if snapshot is None else snapshot - system_project_image_ids(snapshot)


@router.delete("")
async def clear_history(
    request: Request,
    payload: Optional[ChatClearRequest] = None,
    delete_files: bool = False,
    current_subject: str = Depends(get_current_subject),
):
    from starlette.concurrency import run_in_threadpool

    from core.inference.tools import drop_attachment_copies

    cutoff = _archive_cutoff()
    # Fence pending and legacy ids too so a delayed POST cannot recreate a chat.
    thread_ids = (
        list(payload.ids)
        if payload is not None
        else [thread["id"] for thread in await run_in_threadpool(list_chat_threads)]
    )

    files: set[tuple[str, str]] = set()

    def _clear_rows() -> tuple[list[str], list[str], list[str], bool, Optional[set]]:
        """One threadpool call narrows, but does not close, the race where new-chat images get reaped."""
        # The clear keeps the agent's conversations, so nothing below may stop or empty them either.
        thread_ids[:] = [item for item in thread_ids if not thread_system_project(item)]
        files.update(chat_attachment_files())
        if payload is None:
            cleared, cleared_runs, cleared_chat_runs = clear_chat_history(
                include_chat_generation_runs = True
            )
            return (
                cleared,
                cleared_runs,
                cleared_chat_runs,
                False,
                _snapshot_chat_images(),
            )
        # `replayed` comes from the transaction itself; a pre-read would race.
        cleared, cleared_runs, cleared_chat_runs, replayed = clear_chat_history_with_replay_status(
            payload.ids,
            operation_id = payload.operationId,
            include_chat_generation_runs = True,
        )
        if replayed:
            # A replay reaps only the original clear's snapshot, but may need to finish it.
            return (
                cleared,
                cleared_runs,
                cleared_chat_runs,
                True,
                unreaped_clear_operation_image_ids(payload.operationId),
            )
        snapshot = _snapshot_chat_images()
        # Recorded before the reap runs.
        record_clear_operation_reap_scope(payload.operationId, snapshot)
        return cleared, cleared_runs, cleared_chat_runs, False, snapshot

    # The clear reports what it deleted.
    (
        cleared,
        cleared_runs,
        cleared_chat_runs,
        replayed,
        reapable_image_ids,
    ) = await run_in_threadpool(_clear_rows)
    # A chat started mid-clear was never cancelled and could rebuild the sandbox.
    listed = set(thread_ids)
    late = [thread_id for thread_id in cleared if thread_id not in listed]
    _cancel_active_generations(thread_ids)
    if late:
        _cancel_active_generations(late)
    _cancel_research_runs(request, cleared_runs)
    _cancel_chat_generation_runs(request, cleared_chat_runs)
    await run_in_threadpool(
        _remove_thread_rag_data, list(dict.fromkeys(thread_ids + cleared)), cutoff = cutoff
    )
    await run_in_threadpool(
        _forget_claude_agent_sessions, list(dict.fromkeys(thread_ids + cleared))
    )
    await run_in_threadpool(_forget_prompts, thread_ids + cleared)
    await run_in_threadpool(chat_originals.sweep)
    await run_in_threadpool(reclaim_free_space)
    removed, kept = await _remove_sandboxes(list(dict.fromkeys(thread_ids + cleared)), delete_files)
    await run_in_threadpool(drop_attachment_copies, files)
    # Reap uses the original clear's snapshot so a replay can't reach newer chats' images.
    if not replayed or reapable_image_ids:
        from core.inference.search_images import clear_cache
        await run_in_threadpool(clear_cache, reapable_image_ids)
        if payload is not None:
            await run_in_threadpool(mark_clear_operation_caches_cleared, payload.operationId)
    return {
        "status": "deleted",
        "deletedThreadIds": cleared,
        "sandboxes_removed": removed,
        "sandboxes_kept": kept,
    }


@router.get("/pins", response_model = ChatPinsResponse, response_model_exclude_unset = True)
def get_pins(current_subject: str = Depends(get_current_subject)):
    pins = get_chat_pins()
    return ChatPinsResponse() if pins is None else ChatPinsResponse(pinnedIds = pins)


@router.post("/pins/migrate", response_model = ChatPinsResponse, response_model_exclude_unset = True)
def migrate_pins(
    payload: ChatPinsMigrationRequest, current_subject: str = Depends(get_current_subject)
):
    pins = migrate_chat_pins(payload.ids)
    return ChatPinsResponse() if pins is None else ChatPinsResponse(pinnedIds = pins)


@router.get("/settings", response_model = ChatSettingsResponse)
def get_settings(current_subject: str = Depends(get_current_subject)):
    return ChatSettingsResponse(settings = list_chat_settings())


@router.post("/settings/compare-and-set", response_model = ConditionalChatSettingsResponse)
def compare_and_set_settings(
    payload: dict[str, Any], current_subject: str = Depends(get_current_subject)
):
    # Raw dict: typed-body validation echoes input and a NaN would make the 422 itself 500.
    try:
        parsed = ConditionalChatSettingsPayload.model_validate(payload)
    except ValidationError as exc:
        raise HTTPException(status_code = 400, detail = safe_validation_errors(exc.errors())) from exc
    try:
        settings, applied = upsert_chat_settings_merge_if_current(
            parsed.expected.model_dump(exclude_unset = True),
            parsed.patch.model_dump(exclude_unset = True),
            parsed.expectedAbsent,
            parsed.expectedAbsentPaths,
            operation_id = parsed.operationId,
            unpinned_chat_ids = parsed.unpinnedChatIds,
            cancelled_operation_ids = parsed.cancelledOperationIds,
            check_settings = _api_check(_check_api_chat_settings),
        )
        return ConditionalChatSettingsResponse(settings = settings, applied = applied)
    except CorruptSettingsError as exc:
        raise log_and_http_error(
            exc,
            409,
            safe_curated_detail(exc),
            event = "chat_history.compare_and_set_settings_conflict",
            log = logger,
        ) from exc


@router.put("/settings", response_model = ChatSettingsResponse)
def put_settings(payload: dict[str, Any], current_subject: str = Depends(get_current_subject)):
    try:
        parsed = ChatSettingsPayload.model_validate(payload)
    except ValidationError as exc:
        # Raw errors echo input; a NaN would make the 400 handler 500.
        raise HTTPException(status_code = 400, detail = safe_validation_errors(exc.errors())) from exc
    # Atomic read + deep-merge + write in one BEGIN IMMEDIATE so concurrent updates don't clobber.
    try:
        return ChatSettingsResponse(
            settings = upsert_chat_settings_merge(
                parsed.model_dump(exclude_unset = True),
                check_settings = _api_check(_check_api_chat_settings),
            )
        )
    except CorruptSettingsError as exc:
        raise log_and_http_error(
            exc,
            409,
            safe_curated_detail(exc),
            event = "chat_history.put_settings_conflict",
            log = logger,
        ) from exc


class ChatForkRequest(BaseModel):
    messageId: Optional[str] = None
    newThreadId: str
    createdAt: SqliteInt


class ChatForkResponse(BaseModel):
    thread: ChatThread
    messages: list[ChatMessage]
    containerSnapshotWarning: Optional[str] = None


class ChatForkCountResponse(BaseModel):
    count: int


class ChatThreadForkCountsResponse(BaseModel):
    counts: dict[str, int]


def _drop_file_history(thread_id: str) -> None:
    try:
        from core.inference import file_history
        file_history.store().delete_chat(thread_id)
    except Exception:
        logger.warning("Could not remove the file history of %s", thread_id, exc_info = True)


class ChatRewindRequest(BaseModel):
    # The rewound user messages, from the chosen one to the selected branch's tip.
    turn_ids: list[Annotated[str, Field(min_length = 1, max_length = 256)]] = Field(max_length = 5000)
    hidden_turn_ids: list[Annotated[str, Field(min_length = 1, max_length = 256)]] = Field(
        default = [], max_length = 5000
    )
    dry_run: bool = False
    force: bool = False


@router.post("/threads/{thread_id}/rewind")
def rewind_thread_files(
    thread_id: str,
    payload: ChatRewindRequest,
    current_subject: str = Depends(get_current_subject),
):
    """Put back the files this chat's tool calls changed during ``turn_ids``. Moving the
    conversation itself is the client's: it edits the chosen message, which keeps the old branch."""
    from core.inference import file_history, tools
    from hub.services.models import account_access
    from state import active_generations

    if get_chat_thread(thread_id) is None:
        raise HTTPException(status_code = 404, detail = f"Thread {thread_id} not found")
    _refuse_system_thread(thread_id)
    if not payload.dry_run and thread_id in active_generations.active_thread_ids(
        account_access.account_scope()
    ):
        raise HTTPException(
            status_code = 409, detail = "This chat is still generating. Rewind it once it finishes."
        )

    def busy(workdir: str) -> bool:
        with tools._calls_lock:
            return any(os.path.realpath(w) == workdir for w in tools._workdir_calls)

    try:
        history = file_history.store()
        turn_ids = history.with_hidden_turns(
            thread_id, payload.turn_ids, payload.hidden_turn_ids, tools._history_walk, busy
        )
        report = history.rewind(
            thread_id,
            turn_ids,
            tools._history_walk,
            dry_run = payload.dry_run,
            force = payload.force,
            busy = busy,
        )
    except file_history.RewindBusy as exc:
        raise HTTPException(status_code = 409, detail = str(exc)) from exc
    if report.undo_turn_id:
        from core import library
        library.invalidate_listing()
    return report.as_dict()


class ChatEditRef(BaseModel):
    turn_id: str = Field(max_length = 256)
    path: str = Field(min_length = 1, max_length = 4096)


class ChatReplyRef(BaseModel):
    turn_id: str = Field(max_length = 256)
    ids: list[str] = Field(max_length = 5000)


class ChatNetChangesRequest(BaseModel):
    edits: list[ChatEditRef] = Field(max_length = 5000)
    latest_reply: Optional[ChatReplyRef] = None


class ChatNetChange(BaseModel):
    path: str
    status: Literal["added", "modified", "deleted", "unchanged"]
    added: int = 0
    removed: int = 0
    diff: Optional[str] = ""
    truncated: bool = False


_NET_DIFFS_MAX = 8 * 1024 * 1024


class ChatNetChanges(BaseModel):
    files: list[ChatNetChange]
    latest: list[ChatNetChange]


@router.post("/threads/{thread_id}/net-changes", response_model = ChatNetChanges)
def get_thread_net_changes(
    thread_id: str,
    payload: ChatNetChangesRequest,
    current_subject: str = Depends(get_current_subject),
):
    from core.inference import file_history
    from core.project_files import kept_net_file_diff

    if get_chat_thread(thread_id) is None:
        raise HTTPException(status_code = 404, detail = f"Thread {thread_id} not found")
    edits = [(edit.turn_id, edit.path) for edit in payload.edits]

    def changes(edits: list, turn_id: Optional[str] = None) -> list[dict]:
        listed, size = [], 0
        for contents in file_history.store().net_changes(thread_id, edits, turn_id):
            change = kept_net_file_diff(*contents)
            if change is None:
                continue
            length = len(change.get("diff") or "")
            if size + length > _NET_DIFFS_MAX:
                change["diff"] = None
            else:
                size += length
            listed.append(change)
        return listed

    reply = payload.latest_reply
    latest: list[dict] = []
    # The history does not tell the replies to one prompt apart.
    if reply and not chat_turn_had_another_reply(thread_id, reply.turn_id, reply.ids):
        latest = changes([edit for edit in edits if edit[0] == reply.turn_id], reply.turn_id)
    return {"files": changes(edits), "latest": latest}


@router.post("/threads/{thread_id}/fork", response_model = ChatForkResponse)
def fork_thread(
    thread_id: str,
    payload: ChatForkRequest,
    current_subject: str = Depends(get_current_subject),
):
    """Fork a thread at `messageId` -- creates a new thread with
    ancestor msgs [root..messageId] copied with fresh ids. Both
    code-exec container ids reset on the fork. OpenAI snapshot is a
    best-effort enhancement; failure surfaces as
    `containerSnapshotWarning` and the fork still succeeds with a
    clean sandbox.
    """
    import uuid

    from core.inference.tools import session_sandbox_has_files
    from hub.services.models import account_access
    from state import active_generations

    source = get_chat_thread(thread_id)
    if source is None:
        raise HTTPException(status_code = 404, detail = f"Thread {thread_id} not found")
    _refuse_system_thread(thread_id)
    # Refuse while generating: the tip is unsettled and a client check races other tabs.
    if thread_id in active_generations.active_thread_ids(account_access.account_scope()):
        raise HTTPException(
            status_code = 409,
            detail = "This chat is still generating. Fork it once it finishes.",
        )
    if payload.messageId is not None and get_chat_message(thread_id, payload.messageId) is None:
        raise HTTPException(
            status_code = 404,
            detail = f"Message {payload.messageId} not found in thread {thread_id}",
        )
    try:
        forked = fork_chat_thread(
            source_thread_id = thread_id,
            branch_message_id = payload.messageId,
            new_thread_id = payload.newThreadId,
            created_at = payload.createdAt,
            id_factory = lambda: str(uuid.uuid4()),
        )
    except ChatForkActiveGenerationError as exc:
        raise HTTPException(status_code = 409, detail = str(exc)) from exc
    except ChatThreadDeletedError as exc:
        raise _deleted_thread_error(payload.newThreadId) from exc
    if forked is None:
        raise HTTPException(status_code = 404, detail = f"Thread {thread_id} or fork message not found")
    warning: Optional[str] = None
    if (
        source.get("openaiCodeExecContainerId")
        or source.get("anthropicCodeExecContainerId")
        or (not source.get("projectId") and session_sandbox_has_files(thread_id))
    ):
        warning = "Sandbox starts fresh in fork; files from parent are not carried over."
    created_before = _fork_document_cutoff(
        thread_id, forked.get("forkedFromMessageId"), payload.createdAt
    )
    if not _copy_thread_rag_documents(
        thread_id, payload.newThreadId, created_before = created_before
    ):
        warning = " ".join(
            filter(None, [warning, "Documents attached to the parent chat were not copied."])
        )
    messages = list_chat_messages(payload.newThreadId)
    return ChatForkResponse(
        thread = thread_from_row(forked),
        messages = [ChatMessage(**m) for m in messages],
        containerSnapshotWarning = warning,
    )


@router.get(
    "/threads/{thread_id}/messages/{message_id}/forks",
    response_model = ChatForkCountResponse,
)
def get_fork_count(
    thread_id: str,
    message_id: str,
    current_subject: str = Depends(get_current_subject),
):
    return ChatForkCountResponse(count = count_forks_for_message(thread_id, message_id))


@router.get(
    "/threads/{thread_id}/forks",
    response_model = ChatThreadForkCountsResponse,
)
def get_thread_fork_counts(thread_id: str, current_subject: str = Depends(get_current_subject)):
    """Every fork count of a thread in one read, so a rendered thread costs one request."""
    return ChatThreadForkCountsResponse(counts = fork_counts_for_thread(thread_id))


@router.get("/export", response_model = ChatExportResponse)
def export_history(
    archived: bool = Query(False), current_subject: str = Depends(get_current_subject)
):
    from datetime import datetime, timezone

    projects, threads, messages = build_chat_history_export(archived_only = archived)
    head = ChatExportResponse(
        exportedAt = datetime.now(timezone.utc).isoformat(),
        version = 1,
        threadCount = len(threads),
        projects = [ChatProject(**project) for project in projects],
        threads = [thread_from_row(thread) for thread in threads],
        messages = [],
    ).model_dump_json(by_alias = True)
    # One message per line lets the browser read a backup larger than its longest string.
    parts = [head.removesuffix("]}").encode()]
    for i, message in enumerate(messages):
        parts.append(b",\n" if i else b"\n")
        parts.append(_MESSAGE_JSON.dump_json(ChatMessage(**message), by_alias = True))
    parts.append(b"\n]}")
    return _json_response(parts)


@router.get("/memory-context")
async def get_memory_context(
    request: Request,
    thread_id: str,
    context_length: Optional[int] = Query(None, ge = 1, le = 10000000),
    provider_type: Optional[str] = Query(None, max_length = 64),
    provider_id: Optional[str] = Query(None, max_length = 256),
    model: Optional[str] = Query(None, max_length = 512),
    current_subject: str = Depends(get_current_subject),
    compaction_percent: Optional[int] = Query(None, ge = 10, le = 100),
    context_window: Optional[int] = Query(None, ge = 1, le = 10000000),
):
    from core.chat_memory import context, thread_context

    # Mirrors apply_to_request on a connection chat so the preview lists the facts sent.
    window = None
    if (provider_type or provider_id) and await run_in_threadpool(thread_context, thread_id):
        from routes.inference import connection_memory_window
        window = await run_in_threadpool(
            connection_memory_window, provider_type, provider_id, model
        )
        if window is None and provider_id and model:
            from routes.inference import served_memory_window
            from routes.providers import chat_served_window
            window = await served_memory_window(
                provider_type,
                context_window,
                context_length,
                compaction_percent / 100 if compaction_percent else None,
                lambda: chat_served_window(provider_id, model, thread_id, request),
            )
    requested = context_length or window or 4096
    return await run_in_threadpool(
        context, thread_id, min(requested, window) if window else requested
    )
