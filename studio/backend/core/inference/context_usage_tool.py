# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
from typing import Any

CONTEXT_USAGE_TOOL_NAME = "get_context_usage"

DEFAULT_CRITICAL_SHARE = 0.8
WARNING_BAND = 0.2
_MIN_CRITICAL_SHARE = 0.25

CONTEXT_USAGE_TOOL = {
    "type": "function",
    "function": {
        "name": CONTEXT_USAGE_TOOL_NAME,
        "description": "Check context tokens used and remaining, status and when to summarise.",
        "parameters": {
            "type": "object",
            "properties": {
                "threshold": {
                    "type": "number",
                    "description": (
                        "Share of the window (0.25-1.0) at which the status turns critical. "
                        "Warning starts 0.2 below it. Defaults to 0.8."
                    ),
                },
            },
        },
    },
}


def _critical_share(arguments: Any) -> float:
    raw = arguments.get("threshold") if isinstance(arguments, dict) else None
    if type(raw) not in (int, float) or not 0 < raw <= 100:
        return DEFAULT_CRITICAL_SHARE
    return max(_MIN_CRITICAL_SHARE, raw / 100 if raw > 1 else raw)


def context_status(used_share: float, critical_share: float = DEFAULT_CRITICAL_SHARE) -> str:
    if used_share >= 1.0:
        return "overflow"
    if used_share >= critical_share:
        return "critical"
    # Rounded: 0.8 - 0.2 is 0.6000000000000001 in floats, which would call exactly 60% healthy.
    if used_share >= round(critical_share - WARNING_BAND, 9):
        return "warning"
    return "healthy"


_RECOMMENDATIONS = {
    "healthy": "Plenty of room left; carry on.",
    "warning": "Keep tool results small and plan to summarise soon.",
    "critical": "Summarise decisions, open issues and next steps now.",
    "overflow": "Answer briefly and summarise where you stopped.",
}


def context_usage_report(
    usage: dict | None,
    arguments: Any = None,
    *,
    archived: bool | None = None,
    limited: bool = False,
) -> str:
    window = (usage or {}).get("context_window")
    used = (usage or {}).get("tokens_used")
    if type(window) is not int or window <= 0 or type(used) is not int or used < 0:
        return "Error: context usage is not measured for this model."
    critical = _critical_share(arguments)
    share = used / window
    status = context_status(share, critical)
    report: dict[str, Any] = {
        "context_window_tokens": window,
        "tokens_used": used,
        "tokens_remaining": max(0, window - used),
        "percent_used": round(share * 100, 1),
        "status": status,
        "warning_at_percent": round((critical - WARNING_BAND) * 100, 1),
        "critical_at_percent": round(critical * 100, 1),
        "recommendation": _RECOMMENDATIONS[status],
    }
    if not usage.get("exact", True):
        report["estimated"] = True
    messages = usage.get("messages")
    if type(messages) is int and messages >= 0:
        report["message_count"] = messages
    auto = usage.get("auto_compaction")
    if isinstance(auto, bool):
        report["auto_compaction"] = auto
        if auto:
            policy = usage.get("compaction")
            if policy in ("checkpoint", "rolling"):
                report["compaction"] = policy
    if isinstance(archived, bool):
        report["earlier_turns_archived"] = archived
    result = json.dumps(report, separators = (",", ":"))
    if limited and report["tokens_remaining"] < len(result):
        # The usual result budget reserves a quarter-window, even when a short answer fits.
        brief = {k: report[k] for k in ("status", "tokens_remaining", "estimated") if k in report}
        return json.dumps(brief, separators = (",", ":"))
    return result
