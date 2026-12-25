# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


from __future__ import annotations

import json
from typing import Any, Callable, Mapping, Optional

ALLOW = "allow"
ASK = "ask"
CHANGES = "changes"
EVERY_TOOL = "*"
MAX_TOOL_PERMISSIONS = 1024


def saved_permissions(row: Optional[Mapping[str, Any]]) -> dict[str, str]:
    try:
        parsed = json.loads((row or {}).get("tool_permissions_json") or "{}")
    except (TypeError, ValueError):
        return {}
    if not isinstance(parsed, dict):
        return {}
    return {
        name: choice
        for name, choice in parsed.items()
        if choice in (ALLOW, ASK) or (name == EVERY_TOOL and choice == CHANGES)
    }


def permissions_json(choices: Mapping[str, str]) -> Optional[str]:
    kept = {name: choice for name, choice in choices.items() if choice != CHANGES}
    return json.dumps(kept, sort_keys = True) if kept else None


def _hint(tool: Optional[Mapping[str, Any]], *names: str) -> Optional[bool]:
    notes = (tool or {}).get("annotations")
    if not isinstance(notes, Mapping):
        return None
    return next((notes[name] for name in names if isinstance(notes.get(name), bool)), None)


def may_change_something(raw_name: str, tool: Optional[Mapping[str, Any]]) -> bool:
    """The name decides; the server's hint can add a prompt, and only stands in for a name that says nothing."""
    from core.inference import tools

    name = tools._CAMEL_CASE_RE.sub("_", tools._MCP_TERM_SEPARATOR_RE.sub("_", raw_name))
    if _hint(tool, "readOnlyHint", "read_only_hint") is False:
        return True
    if _hint(tool, "destructiveHint", "destructive_hint") is True:
        # Servers that never think about hints leave it true beside readOnlyHint.
        if _hint(tool, "readOnlyHint", "read_only_hint") is not True:
            return True
    if tools._AUTO_UNSAFE_MCP_VERB_RE.search(name):
        return True
    return False


def says_it_only_reads(raw_name: str, tool: Optional[Mapping[str, Any]]) -> bool:
    return _hint(tool, "readOnlyHint", "read_only_hint") is True and not may_change_something(
        raw_name, tool
    )


def asks_by_default(
    name: str,
    raw_name: str,
    tool: Optional[Mapping[str, Any]],
    arguments: Any,
    risky: Callable[[], bool],
) -> bool:
    from core.inference import tools

    if may_change_something(raw_name, tool):
        return True
    if says_it_only_reads(raw_name, tool):
        # The arguments still count: a read aimed at a key file asks.
        return tools.mcp_arguments_are_risky(name, arguments)
    return risky()


def _asks_by_itself(row: Mapping[str, Any]) -> bool:
    from core.inference.mcp_client import is_studio_decisions, is_studio_tools
    from core.inference.mcp_connectors import is_google

    if row.get("builtin_id") or is_studio_tools(row["url"]) or is_studio_decisions(row["url"]):
        return True
    return is_google(row.get("connector_id"))


def needs_approval(
    name: str,
    arguments: Any,
    permission_mode: Optional[str],
    risky: Callable[[], bool],
    *,
    for_agent: bool = False,
) -> bool:
    from core.inference import tools
    from core.inference.mcp_client import MCP_RESOURCE_TOOL, get_cached_tools
    from storage import mcp_servers_db

    if permission_mode == "off":
        return False
    row = (
        mcp_servers_db.get_server_for_tool(name.split("__", 2)[1])
        if name.count("__") >= 2
        else None
    )
    if row is None:
        return True if permission_mode != "auto" else risky()
    raw_name = tools._mcp_raw_tool_name(name)
    choices = saved_permissions(row)
    choice = choices.get(raw_name) or choices.get(EVERY_TOOL)
    if choice == ALLOW:
        return False
    if choice == ASK or permission_mode != "auto":
        return True
    # An agent's call cannot answer the app's own question.
    if (_asks_by_itself(row) and not for_agent) or raw_name == MCP_RESOURCE_TOOL:
        return risky()
    tool = next(
        (
            t
            for t in get_cached_tools(row["id"]) or []
            if isinstance(t, dict) and t.get("name") == raw_name
        ),
        None,
    )
    return asks_by_default(name, raw_name, tool, arguments, risky)
