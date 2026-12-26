# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""An imported recipe's local MCP command was picked by its author, so the user approves it once."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from fastapi import HTTPException

PROBLEM = "recipe_command_approval"
_SETTING = "data_recipe_command:"


def _command(provider: dict[str, Any]) -> tuple[str, list[str], dict[str, str]]:
    # Same coercion as build_mcp_providers, so the approved command is the one that runs.
    args = provider.get("args")
    env = provider.get("env")
    return (
        str(provider.get("command", "")),
        [str(value) for value in args] if isinstance(args, list) else [],
        {str(key): str(value) for key, value in env.items()} if isinstance(env, dict) else {},
    )


def command_approval(provider: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(_command(provider), sort_keys = True).encode()).hexdigest()


def approve_commands(approvals: list[str]) -> None:
    from storage.studio_db import upsert_app_settings
    upsert_app_settings({_SETTING + approval: True for approval in approvals}, read_back = False)


def require_approved_commands(providers: Any) -> None:
    from core.inference.mcp_client import stdio_mcp_enabled
    from storage.studio_db import get_app_settings

    imported = {
        command_approval(provider): provider
        for provider in (providers if isinstance(providers, list) else [])
        if isinstance(provider, dict)
        and provider.get("provider_type") == "stdio"
        and provider.get("imported") is True
    }
    # Where local servers are off the command is skipped, so there is nothing to ask.
    if not imported or not stdio_mcp_enabled():
        return
    approved = get_app_settings([_SETTING + approval for approval in imported])
    commands = []
    for approval, provider in imported.items():
        if approved.get(_SETTING + approval) is True:
            continue
        command, args, env = _command(provider)
        commands.append(
            {
                "name": str(provider.get("name", "")),
                "command": command,
                "args": args,
                "env": sorted(env),
                "approval": approval,
            }
        )
    if commands:
        raise HTTPException(
            status_code = 409,
            detail = {
                "code": PROBLEM,
                "message": "This imported recipe starts a program that you have not approved yet. "
                "Start it from Recipe Studio to review the command.",
                "commands": commands,
            },
            headers = {"X-Unsloth-Problem": PROBLEM},
        )
