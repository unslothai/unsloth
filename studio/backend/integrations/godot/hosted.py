# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Scene tools on the Godot editor running on a hosted Studio installation."""

from __future__ import annotations

import asyncio
import json
import os
import re
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, ValidationError

from core.inference.mcp_client import call_tool_sync
from integrations.editor_preview.thread_scope import thread_scope
from models.mcp_servers import McpServerProbeResult
from state.tool_policy import get_tool_policy
from utils.account_context import current_account
from utils.host_policy import loopback_bind_active, tunnel_connector_active

ADDRESS = "builtin:hosted-godot"
ENDPOINT = "http://127.0.0.1:9080/mcp"
TOKEN_ENV = "UNSLOTH_STUDIO_HOSTED_GODOT_MCP_TOKEN"
AUTH_REQUIRED = "An authenticated Studio owner session is required for hosted Godot tools."

Coordinate = Annotated[FiniteFloat, Field(ge = -100, le = 100)]
Size = Annotated[FiniteFloat, Field(ge = 0.01, le = 100)]


class SceneInput(BaseModel):
    model_config = ConfigDict(extra = "forbid")


class Mesh(SceneInput):
    name: str = Field(pattern = r"^[A-Za-z][A-Za-z0-9 _-]{0,47}$")
    kind: Literal["box", "sphere", "cylinder", "cone", "torus"]
    position: list[Coordinate] = Field(min_length = 3, max_length = 3)
    scale: list[Size] = Field(default = [1, 1, 1], min_length = 3, max_length = 3)
    color: str = Field(default = "#67B8AD", pattern = r"^#[a-fA-F0-9]{6}$")


class AddMeshes(SceneInput):
    meshes: list[Mesh] = Field(min_length = 1, max_length = 24)


_TOOLS = {
    "get_scene": (SceneInput, "Open this chat's Godot scene and inspect its meshes."),
    "add_meshes": (
        AddMeshes,
        "Create and save colored native Godot 3D meshes in this chat's scene. Position and scale are XYZ. Y points up. The default box is one unit across.",
    ),
}


def configured() -> bool:
    return (
        bool(re.fullmatch(r"[a-f0-9]{64}", os.environ.get(TOKEN_ENV, "")))
        and loopback_bind_active()
        and tunnel_connector_active()
    )


def authorized() -> bool:
    account = current_account()
    return (
        configured()
        and get_tool_policy() is not False
        and account.is_owner
        and account.credential_gen is not None
        and not account.via_api_key
    )


def is_server(server: dict) -> bool:
    return server.get("builtin_id") == "godot" and server.get("url") == ADDRESS


def tools() -> list[dict]:
    return [
        {"name": name, "description": description, "inputSchema": model.model_json_schema()}
        for name, (model, description) in _TOOLS.items()
    ]


def _invoke(
    arguments: dict,
    *,
    timeout: float,
    cancel_event = None,
) -> str:
    return call_tool_sync(
        ENDPOINT,
        {"Authorization": "Bearer " + os.environ[TOKEN_ENV]},
        "unsloth_chat_scene",
        arguments,
        timeout = timeout,
        cancel_event = cancel_event,
        config_check = authorized,
    )


async def probe() -> McpServerProbeResult:
    if not authorized():
        return McpServerProbeResult(ok = False, error = AUTH_REQUIRED)
    result = await asyncio.to_thread(_invoke, {"action": "connection"}, timeout = 8)
    try:
        response = json.loads(result)
    except ValueError:
        response = None
    if not isinstance(response, dict) or response.get("connection") != "unsloth-hosted-godot":
        return McpServerProbeResult(
            ok = False,
            error = "Start Godot Editor with Godot MCP Native and the Unsloth scene adapter enabled on the Studio host.",
        )
    return McpServerProbeResult(ok = True, editor_ready = True, tool_count = len(_TOOLS))


def call(
    name: str, arguments: dict, *, timeout: float | None, cancel_event, thread_id: str | None
) -> str:
    if not authorized():
        return "Error: " + AUTH_REQUIRED
    scope = thread_scope(thread_id)
    if not scope:
        return "Error: Open a Studio chat before using Godot tools."
    if name not in _TOOLS:
        return "Error: Unknown hosted Godot tool."
    try:
        payload = _TOOLS[name][0].model_validate(arguments).model_dump()
    except ValidationError as exc:
        return f"Error: {exc.error_count()} invalid Godot tool input field(s). Use the tool schema."
    return _invoke(
        {"action": name, "scope": scope, **payload},
        timeout = min(timeout, 25) if timeout is not None else 25,
        cancel_event = cancel_event,
    )
