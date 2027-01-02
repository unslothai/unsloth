# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import threading
from collections import OrderedDict
from typing import Any, AsyncIterator, NamedTuple, Optional

from storage.api_usage_db import count_app_lines
from utils.account_context import current_account_id

from core.inference.cloud_compaction import (
    SUMMARY_IDLE_TIMEOUT_S,
    SUMMARY_TIMEOUT_S,
    SummaryEmpty,
    SummaryFailed,
    SummaryTimedOut,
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
    provider: str
    model: str
    connection: Optional[str]


def writer_for(client: Any, model: str, connection: Optional[str]) -> Optional[Writer]:
    from core.inference import external_provider as ep

    provider = getattr(client, "provider_type", None)
    if provider == "anthropic" and ep.anthropic_compacts_on_demand(model):
        return Writer(provider, model, connection)
    if provider == "openai_codex":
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
    if writer.provider != "anthropic":
        # A cap would cut the encrypted item off.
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
    except Exception as exc:
        refused = (getattr(exc, "metadata", None) or {}).get("compaction_refused")
        found["error"] = {
            "code": getattr(exc, "status", None),
            "message": str(exc),
            "compaction_refused": refused,
        }
        raise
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
    prompt_tokens: int,
) -> dict:
    calls_off = isinstance(payload.tool_choice, str) and payload.tool_choice == "none"
    limit = _reply_limit(writer, payload.reasoning_effort, prompt_tokens, payload.context_window)
    found: dict[str, Any] = {}
    try:
        try:
            await collect_summary(
                _until_block(
                    count_app_lines(
                        client.stream_chat_completion(
                            messages = messages,
                            model = writer.model,
                            temperature = None,
                            top_p = None,
                            max_tokens = limit,
                            tools = tools,
                            tool_choice = "none" if calls_off else None,
                            enabled_tools = [
                                t for t in hosted_tools or () if t != "image_generation"
                            ],
                            enable_thinking = payload.enable_thinking,
                            reasoning_effort = payload.reasoning_effort,
                            enable_prompt_caching = payload.enable_prompt_caching,
                            prompt_cache_ttl = payload.prompt_cache_ttl,
                            openai_code_exec_container_id = payload.openai_code_exec_container_id,
                            thread_id = thread_id,
                            read_timeout = SUMMARY_TIMEOUT_S + SUMMARY_IDLE_TIMEOUT_S,
                            compact = True,
                        ),
                        "compaction",
                        writer.model,
                        payload.provider_id,
                    ),
                    found,
                ),
                first_line_timeout = SUMMARY_TIMEOUT_S,
                idle_timeout = SUMMARY_TIMEOUT_S,
            )
        except SummaryEmpty:
            pass
        block = found.get("block") or {}
        if not block.get("signature" if writer.provider == "anthropic" else "encrypted_content"):
            raise SummaryEmpty("the provider returned nothing to continue from")
    except SummaryTimedOut:
        raise
    except SummaryFailed:
        if _would_repeat(found.get("error")):
            remember_failure(thread_id, writer)
        raise
    state = {**writer._asdict(), "block": block}
    if writer.provider != "anthropic":
        tokens = found.get("tokens")
        state["tokens"] = tokens or len(block["encrypted_content"]) // 5
    return state


_FAILURES_MAX = 64
_failures: OrderedDict[tuple[str, str, Writer], None] = OrderedDict()
_failures_lock = threading.Lock()


def _would_repeat(error: Optional[dict]) -> bool:
    if error is None:
        return True
    return (
        str(error.get("code")) in ("400", "404", "422")
        and not error.get("compaction_refused")
        and not is_context_overflow_error(str(error.get("message")))
    )


def remember_failure(thread_id: Optional[str], writer: Writer) -> None:
    if not thread_id:
        return
    with _failures_lock:
        _failures[current_account_id(), thread_id, writer] = None
        while len(_failures) > _FAILURES_MAX:
            _failures.popitem(last = False)


def forget_failure(thread_id: Optional[str], writer: Writer) -> None:
    with _failures_lock:
        _failures.pop((current_account_id(), thread_id, writer), None)


def failed_before(thread_id: Optional[str], writer: Writer) -> bool:
    with _failures_lock:
        return (current_account_id(), thread_id, writer) in _failures
