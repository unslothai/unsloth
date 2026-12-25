# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""``find_app_tools`` and ``use_app_tool``: the connected apps the owner shares with agents."""

from __future__ import annotations

from typing import Annotated, Any, Optional

from fastmcp import Context
from fastmcp.tools import ToolResult
from mcp.types import ImageContent, TextContent, ToolAnnotations
from pydantic import Field

from studio_mcp import profile
from studio_mcp.caller import current_caller
from studio_mcp.errors import tool_error
from studio_mcp.media import media_result
from studio_mcp.outputs import AppToolResult, AppTools
from studio_mcp.progress import with_heartbeat
from studio_mcp.tools import READ_ONLY, as_dict, present, route_json, try_json

ROUTE = "/api/mcp/agent-apps"


async def any_shared() -> bool:
    try:
        caller = current_caller()
    except RuntimeError:
        # Listed in process, with no agent to hide them from.
        return True
    return bool(as_dict(await try_json(caller, ROUTE)).get("apps"))


async def find_app_tools(
    query: Optional[str] = None, limit: Annotated[int, Field(ge = 1, le = 10)] = 5
) -> AppTools:
    """Find tools of the apps connected in Unsloth Studio and shared with agents, such as Slack, GitHub or Notion. Unsloth Studio is already signed in to them, so no key or other MCP server is needed. ``query`` is keywords for the action, or a tool's name; leave it out to see which apps are shared and what their tools are called. Each match carries the ``app_id``, ``tool`` and ``input_schema`` to call use_app_tool with. A tool with ``needs_permission`` is refused until the user sets it to Allow on the app's page in Unsloth Studio."""
    return AppTools(
        **await route_json("GET", f"{ROUTE}/tools", params = present(query = query, limit = limit))
    )


@with_heartbeat("Waiting for the app")
async def use_app_tool(
    app_id: str,
    tool: str,
    arguments: Optional[dict[str, Any]] = None,
    ctx: Context = None,
) -> ToolResult:
    """Run one tool that find_app_tools listed and return the app's answer. ``arguments`` follow the tool's ``input_schema``. This acts on the user's real account, so send, change or delete only what the user asked for. When a call needs permission, tell the user what to allow instead of retrying."""
    body = {"app_id": app_id, "tool": tool, "arguments": arguments or {}}
    answer = await route_json("POST", f"{ROUTE}/call", json_body = body)
    if answer["is_error"] and not answer["from_app"]:
        raise tool_error(answer["text"])
    images = [
        ImageContent(type = "image", data = image["data"], mimeType = image["mimeType"])
        for image in answer["images"]
    ]
    if answer["is_error"]:
        # The app's own words go through whole; the path scrub is for Unsloth Studio's errors.
        words = TextContent(type = "text", text = answer["text"])
        return ToolResult(content = [words, *images], is_error = True)
    return media_result(images, AppToolResult(text = answer["text"]))


FACTS = {
    "find_app_tools": {profile.USES_SHARED_APPS},
    "use_app_tool": {profile.USES_SHARED_APPS},
}

TOOLS = (
    (find_app_tools, READ_ONLY),
    (
        use_app_tool,
        ToolAnnotations(readOnlyHint = False, destructiveHint = True, openWorldHint = True),
        AppToolResult.model_json_schema(),
    ),
)
