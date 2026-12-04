"""get_context_usage: lets the model read how full its own context window is (#21421).

Opt-in by name in ``enabled_tools``. The tool loop measures the prompt it is about to send and
hands the numbers over; this module only shapes them into the reply the model reads.
"""

from __future__ import annotations

import json
from typing import Any, Optional

CONTEXT_USAGE_TOOL_NAME = "get_context_usage"

DEFAULT_CRITICAL_SHARE = 0.8
# The warning band sits this far below the critical mark (60-80% by default).
WARNING_BAND = 0.2
_MIN_CRITICAL_SHARE = 0.25

CONTEXT_USAGE_TOOL = {
    "type": "function",
    "function": {
        "name": CONTEXT_USAGE_TOOL_NAME,
        "description": (
            "Report how full YOUR context window is right now: window size, tokens in use, "
            "tokens left, percent used, and a status (healthy, warning, critical, overflow). "
            "Call it before a long task or a large read, and when the status is warning or "
            "worse, wrap up or summarise your progress before continuing."
        ),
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
    # bool is an int: a model sending `true` must not mean 100%.
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return DEFAULT_CRITICAL_SHARE
    share = float(raw)
    # A model that writes 80 means 80%.
    if 1.0 < share <= 100.0:
        share /= 100.0
    # NaN, zero, negatives and anything past 100% mean nothing here.
    if not 0 < share <= 1.0:
        return DEFAULT_CRITICAL_SHARE
    return max(_MIN_CRITICAL_SHARE, share)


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
    "warning": (
        "Much of the window is in use. Keep tool results small and plan to summarise your "
        "progress soon."
    ),
    "critical": (
        "The window is nearly full. Summarise the decisions, open issues and next steps now, "
        "before older turns are compacted or the reply runs out of room."
    ),
    "overflow": (
        "The prompt no longer fits the window. Answer briefly with what you have and summarise "
        "where you stopped."
    ),
}


def context_usage_report(
    usage: Optional[dict],
    arguments: Any = None,
    *,
    archived: Optional[bool] = None,
) -> str:
    """The JSON reply for one call; an Error: string when this request's loop cannot measure."""
    window = (usage or {}).get("context_window")
    used = (usage or {}).get("tokens_used")
    if (
        not isinstance(window, int)
        or isinstance(window, bool)
        or window <= 0
        or not isinstance(used, int)
        or isinstance(used, bool)
        or used < 0
    ):
        return (
            "Error: context usage is not measured for this model, so no figures are available. "
            "Keep answers and tool results short instead."
        )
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
    if isinstance(messages, int) and not isinstance(messages, bool) and messages >= 0:
        report["message_count"] = messages
    auto = usage.get("auto_compaction")
    if isinstance(auto, bool):
        report["auto_compaction"] = auto
        if auto:
            policy = usage.get("compaction")
            if policy in ("checkpoint", "rolling"):
                report["compaction"] = policy
    if isinstance(archived, bool):
        # Only true when search_conversation can reach the turns compaction removed.
        report["earlier_turns_archived"] = archived
    return json.dumps(report)
