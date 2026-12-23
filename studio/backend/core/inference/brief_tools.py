# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Tool descriptions for a small window: the same tools in fewer words."""

from __future__ import annotations

import copy
import json
from collections.abc import Iterator

# The share of the window Studio's own tools may take before they are described in fewer words.
TOOLS_SHARE = 0.2
# Each says what a tool is for, when to call it and what its less obvious parameters mean.
SHORT = {
    "web_search": (
        "Search the web with query, or read one page with url. To read on in a page that was cut, "
        "give its url and start, the character to go on from."
    ),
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
BACKGROUND = " background is only for a server or a job that takes minutes."
# Only some chats have these parameters and no text above explains them.
ADDED = {"image_queries", "lookup", "use_host_gh_config"}


def _described(schema: object) -> Iterator[dict]:
    """Every parameter below ``schema`` that a short text explains, nested ones included."""
    if not isinstance(schema, dict):
        return
    for name, parameter in (schema.get("properties") or {}).items():
        if isinstance(parameter, dict) and name not in ADDED:
            if isinstance(parameter.get("description"), str):
                yield parameter
            yield from _described(parameter)
    yield from _described(schema.get("items"))


def _short(tool: dict) -> dict:
    """``tool`` in few words. One without a text of its own stays as it is: its rules are in there."""
    name = (tool.get("function") or {}).get("name")
    if name not in SHORT:
        return tool
    tool = copy.deepcopy(tool)
    function = tool["function"]
    properties = (function.get("parameters") or {}).get("properties") or {}
    text = SHORT[name]
    if "background" in properties:
        text += BACKGROUND
    # On Windows the terminal names its shell last, and cmd does not take bash syntax.
    text += "".join(str(function.get("description") or "").partition(" The shell is ")[1:])
    function["description"] = text
    for parameter in list(_described(function.get("parameters"))):
        del parameter["description"]
    return tool


def brief_tools(tools: list[dict], room: float, tokens: float) -> list[dict]:
    """``tools``, which cost ``tokens``, as they are when that fits ``room``, else in few words, except
    for as many as still fit in full. Names, parameters, types and allowed values always stay."""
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
    """Whether the window was too small for some of these tools to be described in full."""
    functions = [tool.get("function") or {} for tool in tools if isinstance(tool, dict)]
    return any(
        f.get("name") in SHORT and str(f.get("description")).startswith(SHORT[f["name"]])
        for f in functions
    )


def fit_tool_descriptions(tools: list[dict], window: int) -> list[dict]:
    """``tools`` for a model with this window. MCP tools have their own share and stay as they are."""
    from .tool_loop_controller import MCP_TOOL_SEARCH_NAME
    from .tools import MCP_TOOL_PREFIX

    def is_own(tool: dict) -> bool:
        name = str((tool.get("function") or {}).get("name") or "")
        return name != MCP_TOOL_SEARCH_NAME and not name.startswith(MCP_TOOL_PREFIX)

    own = [tool for tool in tools if is_own(tool)]
    # About four characters of these texts make a token.
    tokens = len(json.dumps(own, ensure_ascii = False)) / 4
    if tokens <= window * TOOLS_SHARE:
        return tools
    brief = iter(brief_tools(own, window * TOOLS_SHARE, tokens))
    return [next(brief) if is_own(tool) else tool for tool in tools]
