# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Hosted scene editing through a fixed, operator-configured Unity CLI MCP server."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, ValidationError

from core.inference.mcp_client import _flatten_result, _MCPCancelled, _race_tool_call
from integrations.editor_preview.thread_scope import thread_scope
from models.mcp_servers import McpServerProbeResult
from state.tool_policy import get_tool_policy
from utils.account_context import current_account
from utils.host_policy import loopback_bind_active, tunnel_connector_active

ADDRESS = "builtin:hosted-unity"
CLI_ENV = "UNSLOTH_STUDIO_HOSTED_UNITY_CLI"
PROJECT_ENV = "UNSLOTH_STUDIO_HOSTED_UNITY_PROJECT"
AUTH_REQUIRED = "An authenticated Studio owner session is required for hosted Unity tools."
COMMAND = "unsloth_chat_scene"

Coordinate = Annotated[FiniteFloat, Field(ge = -100, le = 100)]
Size = Annotated[FiniteFloat, Field(ge = 0.01, le = 100)]


class SceneInput(BaseModel):
    model_config = ConfigDict(extra = "forbid")


class Mesh(SceneInput):
    name: str = Field(pattern = r"^[A-Za-z][A-Za-z0-9 _-]{0,47}$")
    kind: Literal["box", "sphere", "cylinder", "capsule"]
    position: list[Coordinate] = Field(min_length = 3, max_length = 3)
    scale: list[Size] = Field(default = [1, 1, 1], min_length = 3, max_length = 3)
    color: str = Field(default = "#67B8AD", pattern = r"^#[a-fA-F0-9]{6}$")


class AddMeshes(SceneInput):
    meshes: list[Mesh] = Field(min_length = 1, max_length = 24)


_TOOLS = {
    "get_scene": (SceneInput, "Open and inspect this chat's Unity scene and native meshes."),
    "add_meshes": (
        AddMeshes,
        "Create and save colored native Unity 3D meshes in this chat's scene. Positions and scale are XYZ. Y points up.",
    ),
}


def configured() -> bool:
    executable = Path(os.environ.get(CLI_ENV, ""))
    project = Path(os.environ.get(PROJECT_ENV, ""))
    return (
        executable.is_absolute()
        and executable.is_file()
        and os.access(executable, os.X_OK)
        and project.is_absolute()
        and (project / "Packages" / "manifest.json").is_file()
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
    return server.get("builtin_id") == "unity" and server.get("url") == ADDRESS


def tools() -> list[dict]:
    return [
        {"name": name, "description": description, "inputSchema": model.model_json_schema()}
        for name, (model, description) in _TOOLS.items()
    ]


async def _invoke(action: str, scope: str, payload: dict) -> str:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    params = StdioServerParameters(
        command = os.environ[CLI_ENV],
        args = [
            "--no-banner",
            "--non-interactive",
            "mcp",
            "--project-path",
            os.environ[PROJECT_ENV],
            "--tools",
            COMMAND,
        ],
    )
    # The operator pins the executable, project, and tool. This path does not enable user-configured stdio MCP.
    async with stdio_client(params) as (reader, writer):
        async with ClientSession(reader, writer) as session:
            await session.initialize()
            if not authorized():
                return "Error: " + AUTH_REQUIRED
            result = await session.call_tool(
                COMMAND, {"action": action, "scope": scope, "payload": json.dumps(payload)}
            )
            return _flatten_result(result)


async def probe() -> McpServerProbeResult:
    if not authorized():
        return McpServerProbeResult(ok = False, error = AUTH_REQUIRED)
    try:
        result = await asyncio.wait_for(_invoke("connection", "probe", {}), timeout = 10)
    except Exception:
        result = ""
    if result.startswith("Error") or "unsloth-hosted-unity" not in result:
        return McpServerProbeResult(
            ok = False,
            error = "Open the hosted Unity project with Unity Pipeline and the Unsloth scene command enabled.",
        )
    return McpServerProbeResult(ok = True, editor_ready = True, tool_count = len(_TOOLS))


def call(
    name: str, arguments: dict, *, timeout: float | None, cancel_event, thread_id: str | None
) -> str:
    if not authorized():
        return "Error: " + AUTH_REQUIRED
    scope = thread_scope(thread_id)
    if not scope:
        return "Error: Open a Studio chat before using Unity tools."
    if name not in _TOOLS:
        return "Error: Unknown hosted Unity tool."
    try:
        payload = _TOOLS[name][0].model_validate(arguments).model_dump()
    except ValidationError as exc:
        return f"Error: {exc.error_count()} invalid Unity tool input field(s). Use the tool schema."
    try:
        return asyncio.run(
            _race_tool_call(
                _invoke(name, scope, payload),
                min(timeout, 25) if timeout is not None else 25,
                cancel_event,
            )
        )
    except _MCPCancelled:
        return "Error: Unity tool cancelled."
    except asyncio.TimeoutError:
        return "Error: Unity tool timed out."
    except Exception:
        return "Error: Unity's MCP server could not reach the hosted Editor. Check the Unity project and retry."
