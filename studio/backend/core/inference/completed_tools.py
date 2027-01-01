# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from core.inference.context_window import compact_completed_tool_arguments
from core.inference.tool_loop_controller import own_output


def with_tool_receipts(messages, fitted, tokens, limit, count_tokens):
    if limit - tokens < 32:
        return fitted, tokens
    kinds = (
        "edit_file",
        "web_search",
        "search_conversation",
        "background_task",
        "terminal",
        "python",
    )
    live = {id(m) for m in fitted}
    insert = next((i for i, m in enumerate(fitted) if m.get("role") == "user"), None)
    if insert is None:
        return fitted, tokens
    # Only what stands in front: ids like call_0 come back in later turns.
    seen = {m["tool_call_id"] for m in fitted[:insert] if isinstance(m.get("tool_call_id"), str)}
    # Never move a receipt ahead of a retained question that originally preceded it.
    edge = next((i for i, m in enumerate(messages) if m is fitted[insert]), None)
    if edge is None:
        remaining = fitted.count(fitted[insert])
        edge = 0
        for i in reversed(range(len(messages))):
            if messages[i] == fitted[insert]:
                remaining -= 1
                if not remaining:
                    edge = i
                    break
    latest = {}
    user = None
    for i in range(min(edge, len(messages) - 1)):
        message = messages[i]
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

    ceiling = min(limit, tokens + 256)
    groups = []
    for kind in kinds:
        if kind not in latest:
            continue
        u, i = latest[kind]
        question, assistant, reply = messages[u], messages[i], messages[i + 1]
        cid = reply["tool_call_id"]
        body = reply.get("content")
        if (
            cid in seen
            or id(assistant) in live
            or not isinstance(question.get("content"), str)
            or len(question["content"]) > 512
            or not isinstance(body, str)
            or not body
        ):
            continue
        pair, _ = compact_completed_tool_arguments([assistant, reply])
        if len(body) > 384:
            body = own_output(body)
        if len(body) > 384:
            spill = body.rfind(".unsloth_tool_output/")
            tail = body[spill : spill + 160] if 192 <= spill < len(body) - 160 else body[-160:]
            head = body[:192]
            if kind == "background_task":
                state = body.find("\nState: ")
                if state >= 0:
                    line = body[state : state + 77].split("\n", 2)[1]
                    if state + len(line) + 1 > len(head):
                        head = body[: 188 - len(line)] + "...\n" + line
            body = head + "\n[excerpt omitted]\n" + tail
        groups.append(
            {
                u: {"role": "user", "content": question["content"]},
                i: {"role": "assistant", "content": "", "tool_calls": pair[0]["tool_calls"]},
                i + 1: {"role": "tool", "name": kind, "tool_call_id": cid, "content": body},
            }
        )
        seen.add(cid)
        if len(groups) == 3:
            break
    pairs = [groups[0] | other for other in groups[1:]]
    for proposed in pairs + groups[:2]:
        trial = fitted[:insert] + [proposed[k] for k in sorted(proposed)] + fitted[insert:]
        try:
            cost = count_tokens(trial)
        except (RuntimeError, ValueError):
            continue
        if 0 < cost <= ceiling:
            return trial, cost
    return fitted, tokens
