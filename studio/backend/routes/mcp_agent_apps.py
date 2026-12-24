# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import threading
from typing import Optional
from urllib.parse import urlsplit

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from auth.authentication import get_current_subject, request_admitted_without_credential
from core.inference.mcp_client import (
    is_stdio,
    is_studio_decisions,
    is_studio_tools,
    probe_problem,
)
from models.mcp_servers import AgentApp, AgentAppCall, AgentAppResult, AgentApps, AgentAppTool
from storage import mcp_servers_db
from utils.host_policy import is_loopback_host

router = APIRouter(dependencies = [Depends(get_current_subject)])


def can_share(url: str, request: Optional[Request] = None) -> bool:
    if is_stdio(url) or is_studio_tools(url) or is_studio_decisions(url):
        return False
    parts = urlsplit(url)
    port = getattr(request.app.state, "server_port", None) if request else None
    own = port is not None and parts.port == port and is_loopback_host(parts.hostname or "")
    return not (own and parts.path.rstrip("/") == "/mcp")


def _shared_rows(request: Request) -> list[dict]:
    from core.inference.tools import _enabled_mcp_servers
    return [
        row
        for row in _enabled_mcp_servers(mcp_servers_db.list_servers())
        if row.get("shared_with_agents")
        and not row.get("builtin_id")
        and can_share(row["url"], request)
    ]


async def _shared(
    request: Request, no_credential: bool = Depends(request_admitted_without_credential)
) -> list[dict]:
    if no_credential:
        raise HTTPException(status_code = 403, detail = "Shared apps need an Unsloth API key.")
    return await asyncio.to_thread(_shared_rows, request)


def _require_tools_on() -> None:
    from state.tool_policy import get_tool_policy, tools_off_message
    if get_tool_policy() is False:
        raise HTTPException(status_code = 403, detail = tools_off_message())


def _needs_permission(name: str, arguments: dict) -> bool:
    from core.inference.mcp_permissions import needs_approval
    from core.inference.tools import is_high_risk_tool_call
    return needs_approval(
        name, arguments, "auto", lambda: is_high_risk_tool_call(name, arguments), for_agent = True
    )


async def _tools_of(rows: list[dict]) -> list[tuple[dict, str, dict]]:
    from core.inference.tools import _mcp_raw_tool_name, get_enabled_mcp_tools

    by_id = {row["id"]: row for row in rows}
    specs = await get_enabled_mcp_tools(include_stdio = False, server_ids = set(by_id))
    names = [spec["function"]["name"] for spec in specs]
    return [
        (by_id[name.split("__", 2)[1]], _mcp_raw_tool_name(name), spec)
        for name, spec in zip(names, specs)
    ]


@router.get("", response_model = AgentApps)
async def list_agent_apps(rows: list[dict] = Depends(_shared)):
    return AgentApps(apps = [AgentApp(app_id = row["id"], app = row["display_name"]) for row in rows])


@router.get("/tools", response_model = AgentApps)
async def find_agent_app_tools(
    query: str = "",
    limit: int = Query(5, ge = 1, le = 10),
    rows: list[dict] = Depends(_shared),
):
    from core.inference.tools import _mcp_ranked

    _require_tools_on()
    listed = await _tools_of(rows)

    def match() -> list[AgentAppTool]:
        order, exact = _mcp_ranked([spec for _, _, spec in listed], query)
        found = []
        for row, tool, spec in (listed[i] for i in order[: max(limit, exact)]):
            function = spec["function"]
            found.append(
                AgentAppTool(
                    app_id = row["id"],
                    app = row["display_name"],
                    tool = tool,
                    description = function["description"]
                    .removeprefix(f"[{row['display_name']}]")
                    .strip(),
                    input_schema = function["parameters"],
                    needs_permission = _needs_permission(function["name"], {}),
                )
            )
        return found

    tools = await asyncio.to_thread(match)
    apps = []
    for row in rows:
        names = [tool for owner, tool, _ in listed if owner is row]
        apps.append(
            AgentApp(
                app_id = row["id"],
                app = row["display_name"],
                tools = [] if tools else names,
                problem = None if names else probe_problem(row["id"]) or "This app lists no tools.",
            )
        )
    return AgentApps(apps = apps, tools = tools)


@router.post("/call", response_model = AgentAppResult)
async def call_agent_app_tool(payload: AgentAppCall, rows: list[dict] = Depends(_shared)):
    from core.inference.mcp_images import split_images
    from core.inference.tool_loop_controller import strip_result_for_model
    from core.inference.tools import execute_tool

    _require_tools_on()
    row = next((row for row in rows if row["id"] == payload.app_id), None)
    if row is None:
        raise HTTPException(status_code = 404, detail = "No app with this id is shared with agents.")
    app = row["display_name"]
    name = next(
        (
            spec["function"]["name"]
            for _, tool, spec in await _tools_of([row])
            if tool == payload.tool
        ),
        None,
    )
    if name is None:
        raise HTTPException(
            status_code = 404,
            detail = probe_problem(row["id"])
            or f"{app} has no tool named '{payload.tool}' turned on.",
        )
    cancelled = threading.Event()

    def run() -> Optional[str]:
        if _needs_permission(name, payload.arguments):
            return None
        return execute_tool(
            name,
            payload.arguments,
            cancel_event = cancelled,
            mcp_approval = mcp_servers_db.approval_identity(row),
        )

    try:
        result = await asyncio.to_thread(run)
    except asyncio.CancelledError:
        cancelled.set()
        raise
    if result is None:
        raise HTTPException(
            status_code = 403,
            detail = f"{payload.tool} needs permission, and an agent's call cannot ask for it. "
            f"Set the tool to Allow on the {app} page in Unsloth first.",
        )
    text = strip_result_for_model(result, name)
    return AgentAppResult(
        text = text, images = split_images(result)[1], is_error = text.startswith("Error:")
    )
