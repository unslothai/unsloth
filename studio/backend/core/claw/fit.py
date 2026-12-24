# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Fits the prompt into a small context window, so a tool result still has room."""

from __future__ import annotations

import json
from typing import Iterable, Optional

from core.claw.browser import CLAW_BROWSER_TOOLS

TOOL_SHARE = 0.4
MEMORY_SHARE = 0.4
SHORT_INTRO_BELOW = 9216
LAST_REPLY_SHARE = 0.25
REPLY_END_TOKENS = 500
# What Studio adds to the system prompt itself: how to use its tools and to look up older turns.
STUDIO_GUIDANCE_TOKENS = 320

# Dropped in this order until the rest fits; no label: another tool does the same. A job never loses
# what it needs to finish: the first tool of a group decides whether the group is offered at all.
_OPTIONAL: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("the browser", CLAW_BROWSER_TOOLS),
    ("Deep Research", ("start_research",)),
    ("skills", ("read_skill", "create_skill")),
    ("looking up Unsloth's training runs, models and Library", ("studio",)),
    ("", ("python", "claw_status")),
    ("background commands", ("background_task",)),
    ("looking at pictures", ("view_image",)),
    ("scheduled jobs and the heartbeat", ("job", "heartbeat")),
    ("sending files", ("send_file",)),
)


def room(window: int) -> int:
    from core.inference.context_window import prompt_budget
    return prompt_budget(window, None)


def tokens(text: str) -> int:
    """An estimate that is the same on every request, so the prompt stays the same too."""
    ascii_chars = len(text.encode("ascii", "ignore"))
    return int(ascii_chars / 3.6) + len(text) - ascii_chars


def _name(spec: dict) -> str:
    return spec["function"]["name"]


def _specs(enabled: Iterable[str], own: Iterable[dict], skills: bool) -> list[dict]:
    from core.inference.browser_agent import BROWSER_TOOLS
    from core.inference.tool_tasks import BACKGROUND_TASK_TOOL
    from core.inference.tools import ALL_TOOLS, CREATE_SKILL_TOOL, READ_SKILL_TOOL

    known = [*ALL_TOOLS, *BROWSER_TOOLS, *([READ_SKILL_TOOL, CREATE_SKILL_TOOL] if skills else [])]
    wanted = set(enabled)
    return [*(spec for spec in known if _name(spec) in wanted), *own, BACKGROUND_TASK_TOOL]


def _skill_list() -> str:
    from core.inference import skills
    try:
        found = skills.enabled_skills()
    except skills.SkillError:
        return ""
    return skills.format_skill_catalog(found, budget = skills.LARGE_SKILL_CATALOG_BYTES)


def choose(
    window: Optional[int], enabled: Iterable[str], own: Iterable[dict]
) -> tuple[frozenset[str], list[str], int]:
    skill_list = _skill_list() if "read_skill" in enabled else ""
    cost = {
        _name(spec): tokens(json.dumps(spec)) for spec in _specs(enabled, own, bool(skill_list))
    }
    if skill_list:
        cost["read_skill"] += tokens(skill_list)
    left_out: set[str] = set()
    labels = []
    for label, names in _OPTIONAL if window else ():
        if sum(cost.values()) <= room(window) * TOOL_SHARE:
            break
        found = cost.keys() & set(names)
        if names[0] in cost:
            left_out |= found
            labels += [label] if label else []
            for name in found:
                del cost[name]
    return frozenset(left_out), labels, sum(cost.values())


def short_intro(window: Optional[int]) -> bool:
    return bool(window) and room(window) < SHORT_INTRO_BELOW


def last_reply_tokens(window: int, used: int) -> int:
    return int(max(0, room(window) - used - STUDIO_GUIDANCE_TOKENS) * LAST_REPLY_SHARE)


def end_of(text: str, limit: int) -> str:
    """The last lines of ``text`` that take at most ``limit`` tokens."""
    if tokens(text) <= limit:
        return text
    low, high = 0, len(text)
    while low < high:
        middle = (low + high) // 2
        low, high = (middle + 1, high) if tokens(text[middle:]) > limit else (low, middle)
    kept = text[low:]
    line = kept.find("\n") + 1
    return kept[line:] if line < len(kept) // 2 else kept


def memory_tokens(window: int, used: int) -> int:
    return int(max(0, room(window) - used - STUDIO_GUIDANCE_TOKENS) * MEMORY_SHARE)
