# SPDX-License-Identifier: AGPL-3.0-only
"""Optional one-shot handoff during a local agent's checkpoint reset."""

import json
import logging
import time

from core.inference.cloud_compaction import apply_summary

_INSTRUCTION = {
    "role": "user",
    "content": (
        "Write a short handoff for the unfinished task. Preserve the current goal, "
        "constraints, verified facts, exact identifiers, corrections and next step. "
        "Separate completed actions from pending or uncertain ones. Do not call tools."
    ),
}
_LIMIT = 192


def _collect(backend, request, cancel, usage):
    url = f"{backend.base_url}/v1/chat/completions"
    deadline = time.monotonic() + 30
    text = buffer = ""
    finished = False
    with backend._open_stream(url, request, cancel) as (response, first):
        for chunk in backend._iter_text_cancellable(response, cancel, 5, min(first, deadline), 0.5):
            if time.monotonic() > deadline or len(buffer) + len(chunk) > 65536:
                return None
            buffer += chunk
            while "\n" in buffer:
                line, buffer = buffer.split("\n", 1)
                if not line.startswith("data:"):
                    continue
                if line[5:].strip() == "[DONE]":
                    return text.strip() if finished else None
                data = json.loads(line[5:])
                if data.get("error"):
                    return None
                spent = (data.get("usage") or {}).get("completion_tokens")
                if type(spent) is int and 0 < spent <= _LIMIT:
                    usage["completion_tokens"] = spent
                for choice in data.get("choices", []):
                    delta = choice.get("delta") or {}
                    if delta.get("tool_calls") or delta.get("function_call"):
                        return None
                    text += delta.get("content") or ""
                    if len(text) > 4096:
                        return None
                    if choice.get("finish_reason"):
                        finished = choice["finish_reason"] == "stop"
    return text.strip() if finished else None


def handoff(backend, previous, messages, fitted, tools, budget, count, cancel, usage):
    """Keep the deterministic fit intact on any failure, including a cold template."""
    try:
        prefix = previous["messages"]
        if (
            previous.get("continue_final_message")
            or previous.get("tools") != tools
            or messages[: len(prefix)] != prefix
            or messages[-1]["role"] != "tool"
            or any(isinstance(m.get("content"), list) for m in messages)
            or (cancel and cancel.is_set())
        ):
            return None
        lost = [m for m in messages if m["role"] == "tool" and m not in fitted]
        if len(lost) < 2 or sum(len(m.get("content") or "") for m in lost) < 1024:
            return None
        window = min(32768, backend._effective_context_length)
        if count(fitted) + _LIMIT + 64 > budget:
            return None
        request = {
            "messages": messages + [_INSTRUCTION],
            "tools": tools,
            "tool_choice": "none",
            "temperature": 0,
            "max_tokens": _LIMIT,
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": backend._request_reasoning_kwargs(False, None, None) or {},
        }
        rendered = []
        for body in (previous, request):
            tokens = backend.count_chat_tokens(
                body["messages"],
                tools = tools,
                strict = True,
                template_options = body,
                chat_template_kwargs = body.get("chat_template_kwargs"),
                on_prompt = rendered.append,
                should_abort = cancel.is_set if cancel else None,
            )
            if not 0 < tokens <= window - _LIMIT:
                return None
        # Changing tool choice can remove the catalogue from the rendered prefix.
        old, new = rendered
        if (
            not old
            or not new.startswith(old[: max(1, len(old) - 64)])
            or (cancel and cancel.is_set())
        ):
            return None
        text = _collect(backend, request, cancel, usage)
        if (
            text
            and "<think>" not in text
            and "</think>" not in text
            and not (cancel and cancel.is_set())
        ):
            candidate = apply_summary(fitted, text, 0)
            tokens = count(candidate)
            if tokens <= budget:
                return candidate, tokens
    except Exception:
        logging.getLogger(__name__).debug("Skipping optional handoff", exc_info = True)
    return None
