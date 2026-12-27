# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

from typing import Any, Mapping

from core.inference.browser_agent import BROWSER_TOOL_NAMES
from core.inference.computer_use import COMPUTER_TOOL_NAMES
from core.inference.media_chat_tools import MEDIA_CHAT_TOOLS

STEPWISE = BROWSER_TOOL_NAMES | COMPUTER_TOOL_NAMES
# Never deduplicated: an identical call is new work.
REPEATABLE = STEPWISE | MEDIA_CHAT_TOOLS | {"background_task"}
_BUILT_IN_READS = frozenset({"view_image"})
# MCP tools are excluded: readOnlyHint is the server's claim.
_BUILT_IN_SAFE_RERUNS = frozenset({"web_search", "read_skill"})
_STUDIO_MEDIA = frozenset({"generate_image", "generate_audio", "generate_video"})
# In these tools an identical call is new work.
_STUDIO_REPEATS = _STUDIO_MEDIA | {"get_job"}
_mcp_polls: set[str] = set()
_mcp_media: set[str] = set()
_mcp_reads: set[str] = set()

# "A different approach" to a refused picture sent a small model to a code tool.
MEDIA_ERROR_NUDGE = (
    "\n\nIf the message says how to put it right, do that and call this tool once more. "
    "Otherwise tell the user in plain words why it did not work. Do not try to make the "
    "picture, clip or sound with code, files or commands instead."
)
# Without it most answers of a small model were the same call again, written as text.
MEDIA_GIVES_UP_NOTE = (
    "\n\nIt failed twice in the same way, so there are no more tool calls in this reply. "
    "Tell the user now, in plain words, that it did not work and why."
)


ASK_USER_TOOL_NAME = "ask_user"

AWAITS_USER = ("[needs_user_load",)
AWAITS_USER_WHEN_ASKED = ("[not_loaded", "[multi_model_always")
ASKS_THE_USER = "Ask the user to "


def awaits_user(result: str) -> bool:
    if any(tag in result for tag in AWAITS_USER):
        return True
    return ASKS_THE_USER in result and any(tag in result for tag in AWAITS_USER_WHEN_ASKED)


def note_mcp_tool(
    name: str,
    tool: Mapping[str, Any],
    *,
    studio: bool = False,
) -> None:
    if studio and tool.get("name") in _STUDIO_REPEATS:
        _mcp_polls.add(name)
    else:
        _mcp_polls.discard(name)
    if studio and tool.get("name") in _STUDIO_MEDIA:
        _mcp_media.add(name)
    else:
        _mcp_media.discard(name)
    annotations = tool.get("annotations")
    if isinstance(annotations, Mapping) and annotations.get("readOnlyHint") is True:
        _mcp_reads.add(name)
    else:
        _mcp_reads.discard(name)


def repeatable(name: Any) -> bool:
    return name in REPEATABLE or name in _mcp_polls


def makes_media(name: Any) -> bool:
    return name in MEDIA_CHAT_TOOLS or name in _mcp_media


def reads_only(name: Any) -> bool:
    return name in _BUILT_IN_READS or name in _mcp_reads


def safe_to_rerun(name: Any) -> bool:
    return name in _BUILT_IN_SAFE_RERUNS
