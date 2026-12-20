# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Keep a small sample of completed work in its original roles on a local reset."""

from core.inference.context_window import compact_completed_tool_arguments


def with_tool_receipts(messages, fitted, tokens, limit, count_tokens):
    if tokens >= limit:
        return fitted, tokens
    # Include evidence even if intervening checks all used the same tool.
    kinds = ("edit_file", "web_search", "search_conversation", "terminal", "python")
    latest = {}
    user = None
    for i, message in enumerate(messages[:-1]):
        if message.get("role") == "user":
            user = i
        calls = message.get("tool_calls")
        if user is None or message.get("role") != "assistant" or not isinstance(calls, list):
            continue
        if len(calls) != 1 or not isinstance(calls[0], dict):
            continue
        call = calls[0]
        fn = call.get("function")
        if not isinstance(fn, dict) or fn.get("name") not in kinds:
            continue
        name = fn["name"]
        reply = messages[i + 1]
        if (
            reply.get("role") == "tool"
            and isinstance(call.get("id"), str)
            and call["id"]
            and reply.get("tool_call_id") == call["id"]
            and reply.get("name", name) == name
        ):
            latest[name] = (user, i)

    seen = {m["tool_call_id"] for m in fitted if isinstance(m.get("tool_call_id"), str)}
    live = {id(m) for m in fitted}
    insert = next((i for i, m in enumerate(fitted) if m.get("role") == "user"), None)
    if insert is None:
        return fitted, tokens
    # Never move a receipt ahead of a retained question that originally preceded it.
    edge = next((i for i, m in enumerate(messages) if m == fitted[insert]), 0)
    ceiling = min(limit, tokens + 256)
    rows = {}
    best = fitted
    for kind in kinds:
        if kind not in latest:
            continue
        u, i = latest[kind]
        question, assistant, reply = messages[u], messages[i], messages[i + 1]
        cid = reply["tool_call_id"]
        body = reply.get("content")
        if (
            i >= edge
            or cid in seen
            or id(assistant) in live
            or not isinstance(question.get("content"), str)
            or len(question["content"]) > 512
            or not isinstance(body, str)
            or not body
        ):
            continue
        pair, _ = compact_completed_tool_arguments([assistant, reply])
        if len(body) > 384:
            # Keep the actual spill reference even when paging advice pushes it out of the tail.
            spill = body.rfind(".unsloth_tool_output/")
            tail = body[spill : spill + 160] if 192 <= spill < len(body) - 160 else body[-160:]
            body = body[:192] + "\n[excerpt omitted]\n" + tail
        proposed = {
            **rows,
            u: dict(question),
            i: {"role": "assistant", "content": "", "tool_calls": pair[0]["tool_calls"]},
            i + 1: {**reply, "content": body},
        }
        trial = fitted[:insert] + [proposed[k] for k in sorted(proposed)] + fitted[insert:]
        try:
            cost = count_tokens(trial)
        except (RuntimeError, ValueError):
            continue
        if 0 < cost <= ceiling:
            seen.add(cid)
            rows, best, tokens = proposed, trial, cost
    return best, tokens
