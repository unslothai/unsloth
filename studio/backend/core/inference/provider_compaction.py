# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Compaction written by Claude or OpenAI itself, asked for in a request of its own.

Whatever goes wrong here ends in ``SummaryFailed``, and the caller writes Unsloth's summary."""

from __future__ import annotations

import threading
from collections import OrderedDict
from typing import Any, AsyncIterator, Callable, NamedTuple, Optional

from core.inference.cloud_compaction import (
    SUMMARY_IDLE_TIMEOUT_S,
    SUMMARY_TIMEOUT_S,
    SummaryEmpty,
    SummaryFailed,
    collect_summary,
    is_context_overflow_error,
    sse_payload,
)

# platform.claude.com/docs/en/build-with-claude/compaction-on-demand#leave-room-for-the-summary
_CLAUDE_MAX_TOKENS = 16_000
_CLAUDE_MAX_TOKENS_AT_TOP_EFFORT = 64_000
_CLAUDE_MIN_TOKENS = 4_096
_ROOM_MARGIN = 1_000
_BLOCK_FIELDS = ("content", "encrypted_content", "signature")


class Writer(NamedTuple):
    """Who compacts this chat. OpenAI's result is opaque and only read back by the same writer."""

    provider: str
    model: str
    connection: Optional[str]


def writer_for(client: Any, model: str, connection: Optional[str]) -> Optional[Writer]:
    from core.inference import external_provider as ep

    provider = getattr(client, "provider_type", None)
    if provider == "anthropic" and ep.anthropic_compacts_on_demand(model):
        return Writer(provider, model, connection)
    if provider == "openai" and ep.openai_compacts_on_demand(getattr(client, "base_url", None)):
        return Writer(provider, model, connection)
    return None


def reads(writer: Optional[Writer], state: Optional[dict]) -> bool:
    if writer is None or not state or state.get("provider") != writer.provider:
        return False
    # Any Claude model that compacts takes a Claude block (compaction-thinking-blocks#change-the-system-prompt-or-tools).
    return writer.provider == "anthropic" or (state.get("model"), state.get("connection")) == (
        writer.model,
        writer.connection,
    )


def _reply_limit(
    writer: Writer, effort: Optional[str], prompt_tokens: int, window: Optional[int]
) -> Optional[int]:
    room = window - prompt_tokens - _ROOM_MARGIN if window else None
    if room is not None and room < _CLAUDE_MIN_TOKENS:
        raise SummaryFailed("the chat leaves no room for the provider to compact it")
    if writer.provider == "openai":
        # A cap would cut the encrypted item off, and there is no partial one.
        return None
    limit = _CLAUDE_MAX_TOKENS_AT_TOP_EFFORT if effort in ("xhigh", "max") else _CLAUDE_MAX_TOKENS
    return limit if room is None else min(limit, room)


async def _until_block(stream: AsyncIterator[str], found: dict) -> AsyncIterator[str]:
    try:
        async for line in stream:
            payload = sse_payload(line) or {}
            event = payload.get("_toolEvent")
            if isinstance(event, dict) and event.get("type") == "compaction_block":
                found["block"] = {key: event[key] for key in _BLOCK_FIELDS if event.get(key)}
            if isinstance(usage := payload.get("usage"), dict):
                thought = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
                found["tokens"] = (usage.get("completion_tokens") or 0) - (thought or 0)
            if isinstance(error := payload.get("error"), dict):
                found["error"] = error
            yield line
    finally:
        await stream.aclose()


async def compact(
    writer: Writer,
    messages: list[dict],
    payload: Any,
    *,
    client: Any,
    thread_id: Optional[str],
    tools: Optional[list[dict]],
    hosted_tools: Optional[list[str]],
    count: Callable[[list[dict]], int],
) -> dict:
    """The chat's own request plus the ask to compact it, so its cached prefix is reused and the
    thinking Claude signed after these messages stays valid."""
    calls_off = isinstance(payload.tool_choice, str) and payload.tool_choice == "none"
    limit = _reply_limit(writer, payload.reasoning_effort, count(messages), payload.context_window)
    found: dict[str, Any] = {}
    try:
        try:
            await collect_summary(
                _until_block(
                    client.stream_chat_completion(
                        messages = messages,
                        model = writer.model,
                        temperature = None,
                        top_p = None,
                        max_tokens = limit,
                        tools = tools,
                        tool_choice = "none" if calls_off else None,
                        # Its earlier results can only be referred to by a request that draws again.
                        enabled_tools = [t for t in hosted_tools or () if t != "image_generation"],
                        enable_thinking = payload.enable_thinking,
                        reasoning_effort = payload.reasoning_effort,
                        enable_prompt_caching = payload.enable_prompt_caching,
                        prompt_cache_ttl = payload.prompt_cache_ttl,
                        openai_code_exec_container_id = payload.openai_code_exec_container_id,
                        thread_id = thread_id,
                        read_timeout = SUMMARY_TIMEOUT_S + SUMMARY_IDLE_TIMEOUT_S,
                        compact = True,
                    ),
                    found,
                ),
                # The result arrives whole: silence is not a stall.
                first_line_timeout = SUMMARY_TIMEOUT_S,
                idle_timeout = SUMMARY_TIMEOUT_S,
            )
        except SummaryEmpty:
            pass
        block = found.get("block") or {}
        if not block.get("signature" if writer.provider == "anthropic" else "encrypted_content"):
            raise SummaryEmpty("the provider returned nothing to continue from")
    except SummaryFailed:
        if _would_repeat(found.get("error")):
            remember_failure(thread_id, writer.model)
        raise
    state = {**writer._asdict(), "block": block}
    if writer.provider == "openai":
        tokens = found.get("tokens")
        # Roughly four characters a token, less what base64 adds.
        state["tokens"] = tokens or len(block["encrypted_content"]) // 5
    return state


# An unusable result would only repeat, and is billed again. /compact still asks.
_FAILURES_MAX = 64
_failures: "OrderedDict[tuple[str, str], None]" = OrderedDict()
_failures_lock = threading.Lock()


def _would_repeat(error: Optional[dict]) -> bool:
    """Not for a bad key, an empty balance, a busy server, or a chat or saved block that will differ."""
    if error is None:
        return True
    return (
        str(error.get("code")) in ("400", "404", "422")
        and not error.get("compaction_refused")
        and not is_context_overflow_error(str(error.get("message")))
    )


def remember_failure(thread_id: Optional[str], model: str) -> None:
    if not thread_id:
        return
    with _failures_lock:
        _failures[(thread_id, model)] = None
        while len(_failures) > _FAILURES_MAX:
            _failures.popitem(last = False)


def forget_failure(thread_id: Optional[str], model: str) -> None:
    with _failures_lock:
        _failures.pop((thread_id, model), None)


def failed_before(thread_id: Optional[str], model: str) -> bool:
    with _failures_lock:
        return (thread_id, model) in _failures
