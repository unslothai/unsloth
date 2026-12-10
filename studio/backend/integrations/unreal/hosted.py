# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The scene tools exposed to an authenticated Studio owner on a hosted Unreal project."""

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

ADDRESS = "builtin:hosted-unreal"
ORIGIN = "http://127.0.0.1:8000"
ROUTE_ENV = "UNSLOTH_STUDIO_HOSTED_UNREAL_MCP_ROUTE"
TOOLSET = "unsloth_hosted_scene.SceneTools"
NOT_READY = "The hosted Unreal project is not ready. Start Unreal Editor with Unreal MCP and the Unsloth scene toolset enabled, then test again."

Name = Annotated[str, Field(min_length = 1, max_length = 63, pattern = r"^[^\x00-\x1f\x7f]+$")]
Coordinate = Annotated[FiniteFloat, Field(ge = -100000, le = 100000)]
Size = Annotated[FiniteFloat, Field(ge = 0.01, le = 1000)]
Angle = Annotated[FiniteFloat, Field(ge = -360, le = 360)]
Location = Annotated[list[Coordinate], Field(min_length = 3, max_length = 3)]
Scale = Annotated[list[Size], Field(min_length = 3, max_length = 3)]
Rotation = Annotated[list[Angle], Field(min_length = 3, max_length = 3)]


class SceneInput(BaseModel):
    model_config = ConfigDict(extra = "forbid")


class ActorEdit(SceneInput):
    name: Name
    location: Location | None = None
    scale: Scale | None = None
    rotation_degrees: Rotation | None = None


class Actor(ActorEdit):
    kind: Literal["cube", "sphere", "cylinder", "cone", "plane"]
    location: Location


class AddActors(SceneInput):
    actors: list[Actor] = Field(min_length = 1, max_length = 24)


class UpdateActors(SceneInput):
    actors: list[ActorEdit] = Field(min_length = 1, max_length = 24)


_TOOLS = {
    "get_scene": (SceneInput, "Open and inspect this chat's Unreal level and its native actors."),
    "add_actors": (
        AddActors,
        "Create and save native Unreal mesh actors in this chat's level. Location is XYZ in centimeters, rotation is pitch/yaw/roll in degrees, and scale is XYZ. Basic meshes are 100 cm across at scale 1.",
    ),
    "update_actors": (
        UpdateActors,
        "Move, rotate or resize named actors in this chat's Unreal level and save it.",
    ),
}


def _private_route() -> str:
    route = os.environ.get(ROUTE_ENV, "")
    return route if re.fullmatch(r"/mcp-[a-f0-9]{48}", route) else ""


def configured() -> bool:
    return (
        os.environ.get("UNSLOTH_STUDIO_HOSTED_UNREAL_MCP") == "1"
        and bool(_private_route())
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
    return server.get("builtin_id") == "unreal" and server.get("url") == ADDRESS


def tools() -> list[dict]:
    return [
        {"name": name, "description": description, "inputSchema": model.model_json_schema()}
        for name, (model, description) in _TOOLS.items()
    ]


def _invoke(
    tool_name: str,
    arguments: dict,
    *,
    timeout: float,
    cancel_event = None,
) -> str:
    result = call_tool_sync(
        ORIGIN + _private_route(),
        None,
        "call_tool",
        {"toolset_name": TOOLSET, "tool_name": tool_name, "arguments": arguments},
        timeout = timeout,
        cancel_event = cancel_event,
        config_check = authorized,
    )
    try:
        data = json.loads(result)
    except ValueError:
        return result
    if isinstance(data, dict) and isinstance(data.get("returnValue"), str):
        return data["returnValue"]
    return result


async def probe() -> McpServerProbeResult:
    if not authorized():
        return McpServerProbeResult(
            ok = False,
            error = "An authenticated Studio owner session is required for hosted Unreal tools.",
        )
    result = await asyncio.to_thread(_invoke, "connection", {}, timeout = 8)
    if result.strip() != "unsloth-hosted-unreal":
        return McpServerProbeResult(ok = False, error = NOT_READY)
    return McpServerProbeResult(ok = True, editor_ready = True, tool_count = len(_TOOLS))


def call(
    name: str, arguments: dict, *, timeout: float | None, cancel_event, thread_id: str | None
) -> str:
    if not authorized():
        return "Error: Hosted Unreal tools require an authenticated Studio owner session."
    scope = thread_scope(thread_id)
    if not scope:
        return "Error: Open a Studio chat before using Unreal tools."
    if name not in _TOOLS:
        return "Error: Unknown hosted Unreal tool."
    try:
        payload = _TOOLS[name][0].model_validate(arguments).model_dump(exclude_none = True)
    except ValidationError as exc:
        return (
            f"Error: {exc.error_count()} invalid Unreal tool input field(s). Use the tool schema."
        )
    return _invoke(
        "scene_operation",
        {"scope": scope, "action": name, "payload": json.dumps(payload)},
        timeout = min(timeout, 25) if timeout is not None else 25,
        cancel_event = cancel_event,
    )
