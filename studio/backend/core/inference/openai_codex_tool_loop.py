# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Codex transport only; the shared tool loop lives in core.inference.studio_tool_loop."""

from __future__ import annotations

import threading

from dataclasses import dataclass
from collections.abc import AsyncIterator, Callable
from typing import Any

from core.inference.cloud_compaction import is_context_overflow_error
from core.inference.openai_codex_client import CodexTransportError, OpenAICodexClient
from core.inference.prompt_usage import PromptUsage
from core.inference.sse_control_frames import sanitize_provider_sse_line
from core.inference.studio_tool_loop import (
    ToolLoopPolicy,
    ToolLoopRun,
    stream_with_studio_tools,
)


@dataclass(frozen = True)
class CodexRunContext:
    provider_id: str
    thread_id: str | None
    session_id: str | None
    messages: list[dict[str, Any]]
    model: str
    reasoning_effort: str | None
    response_format: dict[str, Any] | None = None
    tool_choice: Any = None
    continue_final_message: bool = False
    supports_vision: bool = False
    promoted_image_parts: tuple = ()
    max_tokens: int | None = None
    context_window: int | None = None
    message_fitter: Callable[..., AsyncIterator] | None = None
    prompt_usage: PromptUsage | None = None


@dataclass(frozen = True)
class CodexToolPolicy:
    tools: list[dict[str, Any]]
    max_calls: int
    timeout: int
    permission_mode: str
    confirm_calls: bool
    bypass_permissions: bool
    rag_scope: dict[str, Any] | None
    nudge_tool_calls: bool | None = None
    deduplicate_tool_calls: bool | None = None
    sandbox_level: str = "high"


class CodexTransport:
    heals_text_tool_calls = False
    sanitizes_provider_frames = True

    def __init__(self, client: OpenAICodexClient, run: CodexRunContext) -> None:
        self._client = client
        self._run = run
        self.prompt_usage = run.prompt_usage
        self.sent_messages = None

    async def stream(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        tool_choice: Any,
        cancel_event: threading.Event,
    ) -> AsyncIterator[str]:
        if self.prompt_usage is not None:
            self.prompt_usage.prepare(self._client, self._run.model, tools, tool_choice)
        original = messages
        max_tokens = self._run.max_tokens
        refusal = None
        block_refused = False
        while True:
            if self._run.message_fitter:
                async for step in self._run.message_fitter(
                    original, tools, messages if refusal else None, block_refused
                ):
                    if isinstance(step, str):
                        yield step
                    elif step is None:
                        raise refusal
                    else:
                        messages, max_tokens = step
            if cancel_event.is_set():
                return
            self.sent_messages = messages
            stream = self._client.stream(
                provider_id = self._run.provider_id,
                thread_id = self._run.thread_id,
                messages = messages,
                model = self._run.model,
                max_tokens = max_tokens,
                reasoning_effort = self._run.reasoning_effort,
                response_format = self._run.response_format,
                tools = tools,
                tool_choice = tool_choice,
                cancel_event = cancel_event,
                continue_final_message = self._run.continue_final_message,
            )
            started = False
            try:
                async for line in stream:
                    started = True
                    line = sanitize_provider_sse_line(line)
                    if line is not None:
                        yield line
                return
            except CodexTransportError as exc:
                block_refused = bool(exc.metadata.get("compaction_refused"))
                if (
                    started
                    or refusal
                    or not self._run.message_fitter
                    or not (block_refused or is_context_overflow_error(str(exc), exc.status))
                ):
                    raise
                refusal = exc
            finally:
                await stream.aclose()


def stream_codex_with_studio_tools(
    client: OpenAICodexClient,
    *,
    run: CodexRunContext,
    policy: CodexToolPolicy,
    cancel_event: threading.Event,
    mcp_image = None,
) -> AsyncIterator[str]:
    async def served_window():
        return run.context_window

    return stream_with_studio_tools(
        CodexTransport(client, run),
        run = ToolLoopRun(
            messages = run.messages,
            session_id = run.session_id,
            thread_id = run.thread_id,
            model = run.model,
            served_window = served_window if run.context_window else None,
            max_tokens = run.max_tokens,
            tool_choice = run.tool_choice,
            continue_final_message = run.continue_final_message,
            supports_vision = run.supports_vision,
            promoted_image_parts = run.promoted_image_parts,
        ),
        policy = ToolLoopPolicy(
            tools = policy.tools,
            max_calls = policy.max_calls,
            timeout = policy.timeout,
            permission_mode = policy.permission_mode,
            confirm_calls = policy.confirm_calls,
            bypass_permissions = policy.bypass_permissions,
            rag_scope = policy.rag_scope,
            auto_heal = False,
            nudge_tool_calls = policy.nudge_tool_calls,
            deduplicate_tool_calls = policy.deduplicate_tool_calls,
            sandbox_level = policy.sandbox_level,
        ),
        cancel_event = cancel_event,
        mcp_image = mcp_image,
    )
