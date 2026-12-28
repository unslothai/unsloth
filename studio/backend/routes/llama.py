# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""llama.cpp update routes fail open; old top-level fields keep their shape."""

from __future__ import annotations

import asyncio
import threading
from typing import Literal, Optional

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, Field

from auth import policy
from auth.authentication import get_current_subject
from loggers import get_logger
from utils.llama_cpp_update import (
    get_backend_status,
    get_update_changelog,
    get_update_status,
    set_reload_loop,
    start_backend_switch,
    start_update,
)
from utils.whisper_cpp_update import heal_missing_install

logger = get_logger(__name__)
router = APIRouter()


class LlamaUpdateJob(BaseModel):
    state: str = Field("idle", description = "idle | running | success | error")
    operation: Optional[Literal["update", "switch"]] = None
    requested_backend: Optional[Literal["auto", "cpu", "cuda", "rocm", "vulkan"]] = None
    message: str = ""
    from_tag: Optional[str] = None
    to_tag: Optional[str] = None
    reload_required: Optional[bool] = None
    error: Optional[str] = None
    progress: Optional[float] = Field(None, description = "0..1 while running, 1 on success.")
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    phases: Optional[dict] = Field(
        None,
        description = (
            "Per-phase breakdown of a chained llama+whisper job "
            "(name -> state/progress/to_tag/...); None for pre-chaining jobs."
        ),
    )


class WhisperSubStatus(BaseModel):
    """The whisper piggyback inside the llama update item."""

    update_available: bool = Field(
        False, description = "True when the chained apply would run a whisper phase."
    )
    installed_tag: Optional[str] = None
    latest_tag: Optional[str] = None
    update_size_bytes: Optional[int] = None
    skip_reason: Optional[str] = Field(
        None,
        description = (
            "Why the whisper phase would be skipped "
            "(up_to_date | local_link | source_build | not_installed | ...)."
        ),
    )
    withdrawn: bool = Field(
        False,
        description = "True when the installed release was taken back and latest_tag replaces it.",
    )


class AudioCppSubStatus(WhisperSubStatus):
    """The audio.cpp phase inside the llama update item; latest_tag is the release this Studio pins."""


class LlamaUpdateStatusResponse(BaseModel):
    supported: bool = Field(
        False,
        description = "True when the install came from an Unsloth prebuilt (has a marker).",
    )
    update_available: bool = Field(
        False,
        description = (
            "True when an update would do something: llama.cpp is behind OR the "
            "whisper piggyback is behind OR audio.cpp is not the pinned release."
        ),
    )
    llama_update_available: bool = Field(
        False, description = "True when the latest llama.cpp release is newer than the install."
    )
    update_component: Optional[Literal["llama", "whisper", "audio"]] = Field(
        None,
        description = "Component whose versions the combined update banner should display.",
    )
    withdrawn: bool = Field(
        False,
        description = (
            "True when the installed llama.cpp release was taken back, so the update returns to "
            "the older latest_tag."
        ),
    )
    stale: bool = Field(
        False, description = "Update available AND install older than the staleness threshold."
    )
    installed_tag: Optional[str] = None
    latest_tag: Optional[str] = None
    published_repo: Optional[str] = None
    installed_at_utc: Optional[str] = None
    age_days: Optional[int] = None
    source_build: bool = Field(
        False, description = "True when there is no marker (source build) but a prebuilt is offered."
    )
    update_size_bytes: Optional[int] = Field(
        None, description = "Download size of the prebuilt Update would fetch, in bytes."
    )
    backend_migration_available: bool = Field(
        False,
        description = (
            "True when the install recorded an AUTOMATIC backend choice and detection "
            "now resolves elsewhere, so Update would move it. Independent of "
            "update_available: the release can be current while the backend has drifted."
        ),
    )
    from_backend: Optional[str] = Field(
        None, description = "Installed backend, when a migration is available."
    )
    to_backend: Optional[str] = Field(
        None, description = "Backend a re-applied automatic selection would install."
    )
    whisper: Optional[WhisperSubStatus] = Field(
        None, description = "Whisper piggyback sub-status; None when the probe is unavailable."
    )
    audio: Optional[AudioCppSubStatus] = Field(
        None, description = "audio.cpp phase sub-status; None when the probe is unavailable."
    )
    job: LlamaUpdateJob = Field(default_factory = LlamaUpdateJob)


class LlamaUpdateChangeLink(BaseModel):
    label: str
    url: str


class LlamaUpdateChange(BaseModel):
    summary: str
    links: list[LlamaUpdateChangeLink] = Field(default_factory = list)


class LlamaUpdateChangelogResponse(BaseModel):
    matched: bool = Field(
        False,
        description = "True when both releases were resolved and compared.",
    )
    installed_tag: Optional[str] = None
    latest_tag: Optional[str] = None
    changes: list[LlamaUpdateChange] = Field(default_factory = list)
    total_changes: int = 0
    truncated: bool = False
    release_url: Optional[str] = None
    error: Optional[str] = None


class LlamaUpdateActionResponse(BaseModel):
    started: bool
    reason: Optional[str] = None
    message: Optional[str] = None
    job: LlamaUpdateJob = Field(default_factory = LlamaUpdateJob)


_llama_update_lock = threading.Lock()
_last_llama_update_step = -1


def _log_llama_update_progress(job: LlamaUpdateJob) -> None:
    """Log one llama_update_progress line per 10% step, not per poll; resets when a new update starts."""
    global _last_llama_update_step
    if job.state != "running" or job.progress is None:
        return
    step = int(max(0.0, min(float(job.progress), 1.0)) * 10)
    with _llama_update_lock:
        prev = _last_llama_update_step
        if step == prev:
            return
        _last_llama_update_step = step
        if step < prev:
            return
    logger.info("llama_update_progress", to_tag = job.to_tag or "", percent = step * 10)


@router.get("/update-status", response_model = LlamaUpdateStatusResponse)
async def llama_update_status(
    force_refresh: bool = Query(
        False, description = "Bypass the 24h release cache for an explicit check."
    ),
    current_subject: str = Depends(get_current_subject),
) -> LlamaUpdateStatusResponse:
    # Off the event loop: detection may probe the host and read GitHub.
    status = await asyncio.to_thread(get_update_status, force_refresh = force_refresh)
    await asyncio.to_thread(heal_missing_install)
    resp = LlamaUpdateStatusResponse(**status)
    _log_llama_update_progress(resp.job)
    return resp


def _refused_for_benchmark() -> Optional[LlamaUpdateActionResponse]:
    """An install unloads the chat model, which a benchmark sweep may be measuring."""
    from routes.benchmarks import refuse_chat_eviction

    try:
        refuse_chat_eviction()
    except RuntimeError as exc:
        return LlamaUpdateActionResponse(
            started = False, reason = "benchmark_running", message = str(exc)
        )
    return None


# Replaces the installation's llama and whisper executables for everyone, so it is owner-only.
@router.post(
    "/update",
    response_model = LlamaUpdateActionResponse,
    dependencies = [Depends(get_current_subject), Depends(policy.require_owner)],
)
async def llama_update(
    current_subject: str = Depends(get_current_subject),
) -> LlamaUpdateActionResponse:
    if refused := _refused_for_benchmark():
        return refused
    set_reload_loop(asyncio.get_running_loop())
    action = await asyncio.to_thread(start_update)
    return LlamaUpdateActionResponse(**action)


@router.get("/update-changelog", response_model = LlamaUpdateChangelogResponse)
async def llama_update_changelog(
    force_refresh: bool = Query(False, description = "Retry the exact release lookups."),
    installed_tag: Optional[str] = Query(
        None,
        max_length = 200,
        description = "Installed tag the caller is displaying; ignored unless it still matches.",
    ),
    latest_tag: Optional[str] = Query(
        None,
        max_length = 200,
        description = "Target the caller is displaying, so a newer one cached meanwhile "
        "does not retarget the comparison.",
    ),
    current_subject: str = Depends(get_current_subject),
) -> LlamaUpdateChangelogResponse:
    result = await asyncio.to_thread(
        get_update_changelog,
        force_refresh = force_refresh,
        installed_tag = installed_tag,
        latest_tag = latest_tag,
    )
    return LlamaUpdateChangelogResponse(**result)


class LlamaBackendOption(BaseModel):
    backend: str = Field(..., description = "auto | cpu | cuda | rocm | vulkan")
    available: bool = Field(
        False, description = "True when a prebuilt for this backend installs on this host."
    )
    unavailable_reason: Optional[str] = Field(
        None,
        description = (
            "unavailable | no_prebuilt | other_release | error | rocm_not_installed | "
            "rocm_no_access, "
            "when available is false."
        ),
    )
    unavailable_detail: Optional[str] = Field(
        None, description = "The resolver's own message for an unavailable backend."
    )
    unavailable_hint: Optional[str] = Field(
        None, description = "What to do so this backend can install, when known."
    )
    applies_to_host: bool = Field(
        True,
        description = (
            "False when this host has no GPU the backend runs on (ROCm with no AMD card), "
            "so the picker leaves it out instead of greying it."
        ),
    )
    resolved_backend: Optional[str] = Field(
        None, description = "For 'auto', the backend hardware detection picks right now."
    )
    release_tag: Optional[str] = None
    download_size_bytes: Optional[int] = None


class LlamaBackendStatusResponse(BaseModel):
    supported: bool = Field(
        False, description = "True when this install's backend can be switched from here."
    )
    reason: Optional[str] = Field(
        None,
        description = (
            "Why it cannot: not_installed | local_link | source_build | no_install_dir "
            "| unresolved (the backend list could not be resolved, e.g. offline)."
        ),
    )
    env_backend: Optional[str] = Field(
        None,
        description = (
            "Backend pinned by UNSLOTH_LLAMA_CPP_BACKEND / UNSLOTH_FORCE_VULKAN. It "
            "overrides a stored choice, so the picker shows it as read-only."
        ),
    )
    backend: Optional[str] = Field(None, description = "What the install runs on now.")
    backend_request: str = Field(
        "auto",
        description = (
            "The recorded choice; 'auto' means hardware detection. A name this "
            "build does not know was written by a newer Unsloth and is read-only."
        ),
    )
    selection_applied: bool = Field(
        True,
        description = (
            "False when the recorded choice is 'auto' and detection would now "
            "resolve to a different backend than the installed one."
        ),
    )
    installed_tag: Optional[str] = None
    options: list[LlamaBackendOption] = Field(default_factory = list)
    job: LlamaUpdateJob = Field(default_factory = LlamaUpdateJob)


class LlamaBackendRequest(BaseModel):
    backend: Literal["auto", "cpu", "cuda", "rocm", "vulkan"] = Field(
        ..., description = "Backend to install. 'auto' restores hardware detection."
    )


@router.get("/backend", response_model = LlamaBackendStatusResponse)
async def llama_backend_status(
    force_refresh: bool = Query(
        False, description = "Bypass the 24h resolver cache for an explicit re-check."
    ),
    max_age_seconds: Optional[float] = Query(
        None,
        ge = 0,
        description = "With force_refresh, accept a resolve at most this many seconds old (capped server-side).",
    ),
    current_subject: str = Depends(get_current_subject),
) -> LlamaBackendStatusResponse:
    # Off the event loop: resolving the options runs the installer's probe.
    status = await asyncio.to_thread(
        get_backend_status, force_refresh = force_refresh, max_age = max_age_seconds
    )
    return LlamaBackendStatusResponse(**status)


@router.post(
    "/backend",
    response_model = LlamaUpdateActionResponse,
    dependencies = [Depends(get_current_subject), Depends(policy.require_owner)],
)
async def llama_backend_switch(
    request: LlamaBackendRequest, current_subject: str = Depends(get_current_subject)
) -> LlamaUpdateActionResponse:
    """Install the llama.cpp build for another backend and record the choice.

    Shares the update job, so it answers already_running rather than starting a
    second writer against the same install; callers poll /update-status for
    progress exactly as they do for an update.
    """
    if refused := _refused_for_benchmark():
        return refused
    logger.info("llama_backend_switch_requested", backend = request.backend)
    set_reload_loop(asyncio.get_running_loop())
    action = await asyncio.to_thread(start_backend_switch, request.backend)
    return LlamaUpdateActionResponse(**action)
