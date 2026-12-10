# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""What the chat tool loop may assume about a tool, keyed by the function name the model calls."""

from __future__ import annotations

from typing import Any, Mapping

from core.inference.browser_agent import BROWSER_TOOL_NAMES
from core.inference.computer_use import COMPUTER_TOOL_NAMES
from core.inference.media_chat_tools import MEDIA_CHAT_TOOLS

# Tools that work a task step by step, where announcing the next step and stopping ends it.
STEPWISE = BROWSER_TOOL_NAMES | COMPUTER_TOOL_NAMES
# Never deduplicated: an identical call is new work (the page as it is now, another image).
REPEATABLE = STEPWISE | MEDIA_CHAT_TOOLS | {"background_task"}
_BUILT_IN_READS = frozenset({"view_image"})
# Rerun once their result is gone. Not MCP (readOnlyHint is the server's claim), not
# knowledge-base searches (their own per-turn cap), not view_image (its pixels travel apart).
_BUILT_IN_SAFE_RERUNS = frozenset({"web_search", "read_skill"})
# Unsloth's own tools where an identical call is new work: get_job's answer moves while a job runs,
# and a generator with no seed draws a fresh one.
_STUDIO_REPEATS = frozenset({"get_job", "generate_image", "generate_audio", "generate_video"})
_mcp_polls: set[str] = set()
# readOnlyHint MCP functions; trusting the hint only makes deduplication stricter.
_mcp_reads: set[str] = set()


# Studio's own question card: a successful call ends the turn and the answer arrives as the next user message.
ASK_USER_TOOL_NAME = "ask_user"

# Results blocked until the user acts: telling the user what to do is the answer, not a stall.
AWAITS_USER = ("[needs_user_load",)
# Blocked on the user only when the hint says so: an agent with load_model or unload_model can act on it itself.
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
    annotations = tool.get("annotations")
    if isinstance(annotations, Mapping) and annotations.get("readOnlyHint") is True:
        _mcp_reads.add(name)
    else:
        _mcp_reads.discard(name)


def repeatable(name: Any) -> bool:
    return name in REPEATABLE or name in _mcp_polls


def reads_only(name: Any) -> bool:
    return name in _BUILT_IN_READS or name in _mcp_reads


def safe_to_rerun(name: Any) -> bool:
    return name in _BUILT_IN_SAFE_RERUNS
