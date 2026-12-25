# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import threading
from typing import Optional
from urllib.parse import urlsplit

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from auth.authentication import get_current_subject, request_admitted_without_credential
from core.inference.mcp_client import (
    APP_FAILED,
    is_stdio,
    is_studio_decisions,
    is_studio_tools,
    probe_problem,
)
from models.mcp_servers import AgentApp, AgentAppCall, AgentAppResult, AgentApps, AgentAppTool
from storage import mcp_servers_db
from utils import mcp_access
from utils.host_policy import is_loopback_host
from utils.studio_tls import loopback_http_port

router = APIRouter(dependencies = [Depends(get_current_subject)])


def can_share(url: str, request: Optional[Request] = None) -> bool:
    try:
        parts = urlsplit(url)
        url_port = parts.port
    except ValueError:
        return False
    if is_stdio(url) or is_studio_tools(url) or is_studio_decisions(url):
        return False
    state = request.app.state if request else None
    ports = {getattr(state, "server_port", None), loopback_http_port(state)} - {None}
    own = url_port in ports and is_loopback_host(parts.hostname or "")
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
    await _require_on()
    return await asyncio.to_thread(_shared_rows, request)


def _off_reason(mcp_tool: Optional[str]) -> Optional[str]:
    from state.tool_policy import get_tool_policy, tools_off_message
    from studio_mcp.gate import OFF_HINT

    if not mcp_access.is_mcp_enabled():
        return OFF_HINT
    if mcp_tool and not mcp_access.tool_enabled(mcp_tool):
        from studio_mcp.tool_access import disabled_message
        return disabled_message(mcp_tool)
    return tools_off_message() if mcp_tool and get_tool_policy() is False else None


async def _require_on(mcp_tool: Optional[str] = None) -> None:
    reason = await asyncio.to_thread(_off_reason, mcp_tool)
    if reason:
        raise HTTPException(status_code = 403, detail = reason)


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

    await _require_on("find_app_tools")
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

    await _require_on("use_app_tool")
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

    def still_allowed() -> bool:
        current = mcp_servers_db.get_server(row["id"])
        return (
            current is not None
            and bool(current.get("shared_with_agents"))
            and _off_reason("use_app_tool") is None
            and not _needs_permission(name, payload.arguments)
        )

    def run() -> tuple[Optional[str], Optional[bool]]:
        if _needs_permission(name, payload.arguments):
            return None, None
        APP_FAILED.set(None)
        result = execute_tool(
            name,
            payload.arguments,
            cancel_event = cancelled,
            mcp_approval = mcp_servers_db.approval_identity(row),
            mcp_still_allowed = still_allowed,
        )
        return result, APP_FAILED.get()

    try:
        result, app_failed = await asyncio.to_thread(run)
    except asyncio.CancelledError:
        cancelled.set()
        raise
    if result is None:
        detail = (
            f"{payload.tool} needs permission, and an agent's call cannot ask for it. "
            f"Set the tool to Allow on the {app} page in Unsloth first."
        )
        # The page already shows Allow when only the arguments ask, and picking it again saves nothing.
        if not await asyncio.to_thread(_needs_permission, name, {}):
            detail = (
                f"{payload.tool} needs permission for these arguments, and an agent's call cannot "
                f"ask for it. On the {app} page in Unsloth, set the tool to Ask and then to Allow."
            )
        raise HTTPException(status_code = 403, detail = detail)
    text = strip_result_for_model(result, name)
    is_error = app_failed is not False
    return AgentAppResult(
        text = text.removeprefix("Error: ") if is_error else text,
        images = split_images(result)[1],
        is_error = is_error,
        from_app = app_failed is not None,
    )
