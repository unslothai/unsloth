# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import copy
import json
from collections.abc import Iterator

TOOLS_SHARE = 0.2
SHORT = {
    "web_search": "Search or read a page.",
    "python": "Run Python with relative paths. Files persist for the user.",
    "terminal": "Run shell commands with relative paths. Files persist for the user.",
    "edit_file": (
        "Batch exact old_string to new_string edits per file. Match once unless replace_all. "
        "One empty old_string creates a file."
    ),
    "render_html": (
        "Show the user a page or an interactive canvas. code is one complete HTML document with its "
        "CSS and JavaScript inside."
    ),
    "update_todos": (
        "For 3+ steps, send the full checklist at each start and finish. At most one in_progress."
    ),
    "read_skill": (
        "Read an enabled skill by name before doing the kind of work it is for. resource is another "
        "file of that skill, offset the character to read on from."
    ),
    "background_task": "Check, wait for or stop a task using its returned task_id.",
    "update_memory": (
        "Save a lasting preference or a project fact or decision as soon as the user states or "
        "corrects it, without being asked to. value is one full sentence, null to forget. Never for "
        "questions, one-time requests or your own answers."
    ),
    "ask_user": "End the turn for one essential choice with no sensible default.",
}
# Told in one text what url and query take, small models search for an address instead of opening it.
FIELDS = {
    "web_search": {
        "url": "Page the user gave or you found.",
        "query": "Search terms. For URLs use url instead.",
        "start": "Character offset.",
    },
}
BACKGROUND = " Use background only for servers or jobs taking minutes."
# Keep their descriptions: every other parameter must be explained by its short text.
KEPT = {"image_queries", "key", "lookup", "scope", "use_host_gh_config"}


def _described(schema: object) -> Iterator[dict]:
    if not isinstance(schema, dict):
        return
    for name, parameter in (schema.get("properties") or {}).items():
        if isinstance(parameter, dict) and name not in KEPT:
            if isinstance(parameter.get("description"), str):
                yield parameter
            yield from _described(parameter)
    yield from _described(schema.get("items"))


def _short(tool: dict) -> dict:
    name = (tool.get("function") or {}).get("name")
    if name not in SHORT:
        return tool
    tool = copy.deepcopy(tool)
    function = tool["function"]
    properties = (function.get("parameters") or {}).get("properties") or {}
    text = SHORT[name]
    if "background" in properties:
        text += BACKGROUND
    # Keep the Windows shell note: cmd does not take bash syntax.
    text += "".join(str(function.get("description") or "").partition(" The shell is ")[1:])
    function["description"] = text
    for parameter in list(_described(function.get("parameters"))):
        del parameter["description"]
    fields = {field: text for field, text in FIELDS.get(name, {}).items() if field in properties}
    if fields:
        told = {field: {**properties[field], "description": text} for field, text in fields.items()}
        function["parameters"]["properties"] = {**told, **{**properties, **told}}
    return tool


def brief_tools(tools: list[dict], room: float, tokens: float) -> list[dict]:
    """Fit ``tools`` to ``room``, keeping as many in full as fit. Names, parameters, types and allowed values stay."""
    if not tools or tokens <= room:
        return tools

    def size(value: object) -> int:
        return len(json.dumps(value, ensure_ascii = False))

    brief = [_short(tool) for tool in tools]
    left = room * size(tools) / tokens - size(brief)
    more = [size(tool) - size(short) for tool, short in zip(tools, brief)]
    for place in sorted(range(len(tools)), key = lambda place: (more[place], place)):
        if more[place] > left:
            break
        brief[place] = tools[place]
        left -= max(more[place], 0)
    return brief


def in_few_words(tools: list[dict]) -> bool:
    functions = [tool.get("function") or {} for tool in tools if isinstance(tool, dict)]
    return any(
        f.get("name") in SHORT and str(f.get("description")).startswith(SHORT[f["name"]])
        for f in functions
    )


def fit_tool_descriptions(tools: list[dict], window: int) -> list[dict]:
    from .tool_loop_controller import MCP_TOOL_SEARCH_NAME
    from .tools import MCP_TOOL_PREFIX

    def is_own(tool: dict) -> bool:
        name = str((tool.get("function") or {}).get("name") or "")
        return name != MCP_TOOL_SEARCH_NAME and not name.startswith(MCP_TOOL_PREFIX)

    own = [tool for tool in tools if is_own(tool)]
    tokens = len(json.dumps(own, ensure_ascii = False)) / 4
    if tokens <= window * TOOLS_SHARE:
        return tools
    brief = iter(brief_tools(own, window * TOOLS_SHARE, tokens))
    return [next(brief) if is_own(tool) else tool for tool in tools]
