# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import copy
import json
from collections.abc import Iterator

TOOLS_SHARE = 0.2
SHORT = {
    "web_search": "Search the web, or read one page.",
    "python": (
        "Run Python code and return its output. Files in the working directory stay and are shown to "
        "the user: use relative paths."
    ),
    "terminal": (
        "Run a shell command and return its output. Files in the working directory stay and are shown "
        "to the user: use relative paths."
    ),
    "edit_file": (
        "Change a file: each old_string, copied exactly from the file, is replaced by its new_string. "
        "It must match one place unless replace_all is set. Send all changes to a file in one call. "
        "One edit with an empty old_string creates the file."
    ),
    "render_html": (
        "Show the user a page or an interactive canvas. code is one complete HTML document with its "
        "CSS and JavaScript inside."
    ),
    "update_todos": (
        "Show the user a checklist for a task of three or more steps. Send the whole list each time a "
        "step starts or finishes, with at most one in_progress."
    ),
    "read_skill": (
        "Read an enabled skill by name before doing the kind of work it is for. resource is another "
        "file of that skill, offset the character to read on from."
    ),
    "connect_app": (
        "Show the user a card to connect an app or MCP server, only when they ask for one. config is "
        "its MCP address, command or JSON config; leave it out for a well-known app. Never include a "
        "key or password."
    ),
    "background_task": (
        "Check on (status), wait for or stop a python or terminal call that is running in the "
        "background. task_id is in that call's result."
    ),
    "update_memory": (
        "Save a lasting preference or a project fact or decision as soon as the user states or "
        "corrects it, without being asked to. value is one full sentence, null to forget. Never for "
        "questions, one-time requests or your own answers."
    ),
    "ask_user": (
        "Ask one multiple-choice question when a missing decision changes the work and has no "
        "sensible default. This ends your turn."
    ),
}
# Told in one text what url and query take, small models search for an address instead of opening it.
FIELDS = {
    "web_search": {
        "url": "The address of a page to read, such as one the user gave.",
        "query": "The words to search for. To read a page whose address you have, give url instead.",
        "start": "To read on in a page that was cut: the character to go on from.",
    },
}
BACKGROUND = " background is only for a server or a job that takes minutes."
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
