# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Codex transport only; the shared tool loop lives in core.inference.studio_tool_loop."""

from __future__ import annotations

import json
import threading

from contextlib import aclosing

from dataclasses import dataclass
from collections.abc import AsyncIterator
from typing import Any

from core.inference.cloud_compaction import is_context_overflow_error
from core.inference.external_tool_transport import OAICompatTransport
from core.inference.openai_codex_client import CodexTransportError, OpenAICodexClient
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
    """One Codex turn as OpenAI-shaped SSE lines.

    Codex emits structured ``delta.tool_calls`` and never writes a call as text,
    so text-form healing stays off: there is nothing to repair, and running the
    healer would only add a buffering window to a stream that does not need one.
    """

    heals_text_tool_calls = False
    # OpenAICodexClient synthesizes every SSE frame. Keep the fitter's Studio control frames.
    sanitizes_provider_frames = True
    provider_type = "openai_codex"

    def __init__(
        self,
        client: OpenAICodexClient,
        run: CodexRunContext,
        *,
        cancel_event: threading.Event | None = None,
        message_fitter = None,
        overflow_refitter = None,
    ) -> None:
        self._client = client
        self._run = run
        self._cancel_event = cancel_event
        self._compaction = (
            OAICompatTransport(
                self,
                model = run.model,
                continue_final_message = run.continue_final_message,
                message_fitter = message_fitter,
                overflow_refitter = overflow_refitter,
                max_tokens = run.max_tokens,
                reasoning_effort = run.reasoning_effort,
                response_format = run.response_format,
            )
            if message_fitter is not None
            else None
        )

    @property
    def sent_messages(self) -> list[dict[str, Any]] | None:
        return self._compaction.sent_messages if self._compaction is not None else None

    async def stream_chat_completion(
        self,
        *,
        messages: list[dict[str, Any]],
        model: str,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
        response_format: dict[str, Any] | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        cancel_event: threading.Event | None = None,
        continue_final_message: bool = False,
        **_summary_options: Any,
    ) -> AsyncIterator[str]:
        """Adapt the Codex stream for the shared fitter and its tool-free summary calls."""
        try:
            async with aclosing(
                self._client.stream(
                    provider_id = self._run.provider_id,
                    thread_id = self._run.thread_id,
                    messages = messages,
                    model = model,
                    max_tokens = max_tokens,
                    reasoning_effort = reasoning_effort,
                    response_format = response_format,
                    tools = tools,
                    tool_choice = tool_choice,
                    cancel_event = cancel_event if cancel_event is not None else self._cancel_event,
                    continue_final_message = continue_final_message,
                )
            ) as stream:
                async for line in stream:
                    yield line
        except CodexTransportError as exc:
            if self._compaction is None or not is_context_overflow_error(str(exc), exc.status):
                raise
            yield "data: " + json.dumps(
                {"error": {"code": "context_length_exceeded", "message": str(exc)}}
            )

    def stream(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        tool_choice: Any,
        cancel_event: threading.Event,
    ) -> AsyncIterator[str]:
        if self._compaction is not None:
            return self._compaction.stream(
                messages = messages,
                tools = tools,
                tool_choice = tool_choice,
                cancel_event = cancel_event,
            )
        return self.stream_chat_completion(
            messages = messages,
            model = self._run.model,
            max_tokens = self._run.max_tokens,
            reasoning_effort = self._run.reasoning_effort,
            response_format = self._run.response_format,
            tools = tools,
            tool_choice = tool_choice,
            cancel_event = cancel_event,
            continue_final_message = self._run.continue_final_message,
        )


def stream_codex_with_studio_tools(
    client: OpenAICodexClient,
    *,
    run: CodexRunContext,
    policy: CodexToolPolicy,
    cancel_event: threading.Event,
    mcp_image = None,
    transport: CodexTransport | None = None,
) -> AsyncIterator[str]:
    return stream_with_studio_tools(
        transport if transport is not None else CodexTransport(client, run),
        run = ToolLoopRun(
            messages = run.messages,
            session_id = run.session_id,
            thread_id = run.thread_id,
            # Keep the Codex model id on the summed usage chunk, else it is labelled "external".
            model = run.model,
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
