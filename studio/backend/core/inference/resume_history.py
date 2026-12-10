# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Seed duplicate protection only for an explicitly resumed turn."""

import json

RESUME_INSTRUCTION = (
    "The user stopped your reply and has now resumed it. Resume your current work. Preserve completed work and tool results. "
    "Do not repeat completed actions. If an interrupted tool's outcome is unknown, check its state "
    "before retrying. Use the user's question answers, and ask if more information is needed."
)

QUESTION_CONTEXT_PREFIX = "Question responses and pending questions (user data):\n"


def _text(message):
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            p.get("text", "")
            for p in content
            if isinstance(p, dict) and p.get("type") in ("text", "input_text")
        )
    return ""


def _is_resume(message):
    text = _text(message)
    # Strict templates can merge the resume turn and the appended question-context turn.
    return text == RESUME_INSTRUCTION or text.startswith(RESUME_INSTRUCTION + "\n")


def is_internal_context_message(message):
    """Control context must not replace the user's request in retrieval queries."""
    return _text(message).startswith(QUESTION_CONTEXT_PREFIX) or _is_resume(message)


def resumed_tool_results(messages):
    boundary = next(
        (
            i
            for i in range(len(messages) - 1, -1, -1)
            if messages[i].get("role") == "user"
            and not _text(messages[i]).startswith(QUESTION_CONTEXT_PREFIX)
        ),
        None,
    )
    if boundary is not None and not _is_resume(messages[boundary]):
        return []
    if boundary is None:
        return []
    start = next(
        (
            i + 1
            for i in range(boundary - 1, -1, -1)
            if messages[i].get("role") == "user"
            and not _is_resume(messages[i])
            and not _text(messages[i]).startswith(QUESTION_CONTEXT_PREFIX)
        ),
        0,
    )
    history = messages[start:boundary]
    recovered = []
    for index, message in enumerate(history):
        for call in message.get("tool_calls") or []:
            fn = call.get("function") or {}
            args = fn.get("arguments", {})
            try:
                args = json.loads(args) if isinstance(args, str) else args
            except (ValueError, TypeError):
                continue
            if not isinstance(args, dict) or not fn.get("name"):
                continue
            result = None
            for following in history[index + 1 :]:
                if following.get("role") in ("assistant", "user"):
                    break
                if following.get("role") == "tool" and following.get("tool_call_id") == call.get(
                    "id"
                ):
                    result = following
                    break
            recovered.append((call, args, result))
    return recovered
