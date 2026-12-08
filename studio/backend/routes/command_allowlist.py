# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Settings > terminal commands: the user's allowlist of commands that never stop to ask."""

import asyncio

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field

from auth.authentication import get_current_subject
from auth.policy import OwnerOnly
from core.inference.command_allowlist import MAX_ENTRY_CHARS, AllowlistStoreError
from loggers import get_logger

logger = get_logger(__name__)

router = APIRouter()


class CommandAllowlistStatus(BaseModel):
    commands: list[str] = []


class CommandRequest(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    command: str = Field(min_length = 1, max_length = MAX_ENTRY_CHARS)


def _status() -> CommandAllowlistStatus:
    from core.inference import command_allowlist

    return CommandAllowlistStatus(commands = command_allowlist.get_allowlist())


@router.get("", response_model = CommandAllowlistStatus, dependencies = [OwnerOnly])
async def get_command_allowlist(current_subject: str = Depends(get_current_subject)):
    """The owner manages this list in Settings; the approval cards never read it."""
    return await asyncio.to_thread(_status)


@router.post("", response_model = CommandAllowlistStatus, dependencies = [OwnerOnly])
async def allow_terminal_command(
    payload: CommandRequest, current_subject: str = Depends(get_current_subject)
):
    """Allow one command, exactly as written; allowing `git` trusts git entirely."""
    from core.inference import command_allowlist

    try:
        commands = await asyncio.to_thread(command_allowlist.add_command, payload.command)
    except AllowlistStoreError as exc:
        # A locked-database blip is the server's condition, not a bad entry: retryable 503.
        raise HTTPException(status_code = 503, detail = str(exc)) from None
    except ValueError as exc:
        raise HTTPException(status_code = 400, detail = str(exc)) from None
    logger.info(
        "settings.terminal_command_allowed subject=%s command=%s", current_subject, payload.command
    )
    return CommandAllowlistStatus(commands = commands)


@router.delete("", response_model = CommandAllowlistStatus, dependencies = [OwnerOnly])
async def remove_terminal_command(
    command: str = Query(min_length = 1, max_length = MAX_ENTRY_CHARS),
    current_subject: str = Depends(get_current_subject),
):
    from core.inference import command_allowlist

    try:
        commands = await asyncio.to_thread(command_allowlist.remove_command, command)
    except AllowlistStoreError as exc:
        raise HTTPException(status_code = 503, detail = str(exc)) from None
    logger.info(
        "settings.terminal_command_removed subject=%s command=%s", current_subject, command
    )
    return CommandAllowlistStatus(commands = commands)
