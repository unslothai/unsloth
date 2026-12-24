# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Tool loop over ExternalProviderClient.stream_chat_completion, which every external provider uses"""

from __future__ import annotations

import asyncio
import contextlib
import threading

from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

from core.inference.cloud_compaction import (
    fit_steps as _fit_steps,
    sse_line_refuses_tools,
    stream_with_overflow_retry,
)
from core.inference.external_provider import (
    CONTINUATION_FLAG_PROVIDERS,
    ExternalProviderClient,
    _is_kimi_k3,
    with_studio_timings,
)


# The cancel paths only set a threading.Event, so poll it (same interval as the Codex client).
_CANCEL_POLL_S = 0.05


async def _await_cancel(cancel_event: threading.Event) -> None:
    while not cancel_event.is_set():
        await asyncio.sleep(_CANCEL_POLL_S)


class OAICompatTransport:
    """One provider turn as OpenAI-shaped SSE lines.

    Sampling parameters and the provider-hosted tool flags (``enabled_tools``,
    the code-execution container ids, prompt caching, thinking) are captured
    once and replayed on every follow-up turn. Dropping them after the first
    turn would silently change sampling mid-answer and revoke the provider's own
    hosted tools as soon as a local tool ran.
    """

    heals_text_tool_calls = True
    # The client already sanitized upstream lines; what remains here is our own synthesized frames.
    sanitizes_provider_frames = True
    grammar_tools: list[dict[str, Any]] | None = None
    before_send: Callable[[list[dict[str, Any]]], list[dict[str, Any]]] | None = None

    def __init__(
        self,
        client: ExternalProviderClient,
        *,
        model: str,
        continue_final_message: bool | None = None,
        message_fitter: Callable[
            [list[dict[str, Any]], list[dict[str, Any]] | None],
            Awaitable[tuple[list[dict[str, Any]], int | None, str | None]],
        ]
        | None = None,
        overflow_refitter: Callable[..., Any] | None = None,
        tools_refused_refitter: Callable[..., Any] | None = None,
        first_turn_overrides: dict[str, Any] | None = None,
        reply_limit: Callable[[list[dict[str, Any]], list[dict[str, Any]] | None], int]
        | None = None,
        native_tool_format: Any = None,
        prompt_usage = None,
        thought_closers_for: Callable[[dict[str, Any]], tuple[str, ...]] | None = None,
        hosted_tool_kwargs: Callable[[list[str] | None], dict[str, Any]] | None = None,
        **request_kwargs: Any,
    ) -> None:
        """message_fitter: coroutine or async generator yielding progress lines, then (messages,
        max_tokens, line); overflow_refitter: same shape, once per provider turn on too-long refusal
        before output; first_turn_overrides: replace kwargs on turn 1 only; reply_limit (only if
        no max_tokens) sizes it from the fitted prompt's leftover window; hosted_tool_kwargs:
        from enabled_tools to the hosted-tool kwargs, called before every send."""
        self._client = client
        self.prompt_usage = prompt_usage
        self._model = model
        self._continue_final_message = continue_final_message
        self._message_fitter = message_fitter
        self._overflow_refitter = overflow_refitter
        # Same shape as overflow_refitter: refits for a resend without tools when the server refuses them.
        self._tools_refused_refitter = tools_refused_refitter
        self._tools_withdrawn = False
        self._first_turn_overrides = dict(first_turn_overrides or {})
        self._reply_limit = reply_limit
        self._request_kwargs = request_kwargs
        self._hosted_tool_kwargs = hosted_tool_kwargs
        self.native_tool_format = native_tool_format
        self._thought_closers_for = thought_closers_for
        # Anthropic can leave a hosted call pending beside a client call; its continuation accepts only tool results.
        self.tool_result_only_continuation = client.provider_type == "anthropic"
        self._initial_message_count: int | None = None
        self.sent_messages: list[dict[str, Any]] | None = None
        self._last_tools: list[dict[str, Any]] | None = None
        # Always, as the local GGUF loop does: preserve_thinking hides earlier turns, never this turn's tool rounds.
        self.preserves_reasoning = client.provider_type in (
            "llama_cpp",
            "unsloth_studio",
            "vllm",
            "minimax",
            "deepseek",
        ) or _is_kimi_k3(client.provider_type, model)

    def stream(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        tool_choice: Any,
        cancel_event: threading.Event,
    ) -> AsyncIterator[str]:
        if self._tools_withdrawn:
            tools, tool_choice = None, None
        if tools:
            self._last_tools = tools
        elif self.tool_result_only_continuation and self._last_tools:
            tools, tool_choice = self._last_tools, "none"
        if self._initial_message_count is not None and self.tool_result_only_continuation:
            # Promoted MCP images join the tool result: a new user turn would end a pending server-tool turn.
            normalized = list(messages[: self._initial_message_count])
            for message in messages[self._initial_message_count :]:
                if (
                    message.get("role") == "user"
                    and normalized
                    and normalized[-1].get("role") == "tool"
                ):
                    parts = []
                    for source in (normalized[-1], message):
                        content = source.get("content")
                        if isinstance(content, list):
                            parts.extend(content)
                        elif isinstance(content, str) and content:
                            parts.append({"type": "text", "text": content})
                    normalized[-1] = {**normalized[-1], "content": parts}
                else:
                    normalized.append(message)
            messages = normalized
        elif self._initial_message_count is None:
            self._initial_message_count = len(messages)
        return self._cancellable(
            self._stream_provider(messages, tools, tool_choice),
            cancel_event,
        )

    async def _stream_provider(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None, tool_choice: Any
    ) -> AsyncIterator[str]:
        request_kwargs = dict(self._request_kwargs)
        unfitted = messages
        if self.prompt_usage is not None:
            self.prompt_usage.prepare(self._client, self._model, tools, tool_choice)
        if self._first_turn_overrides:
            request_kwargs.update(self._first_turn_overrides)
            self._first_turn_overrides = {}
        if self._message_fitter is not None:
            fit = None
            async for step in _fit_steps(self._message_fitter(messages, tools)):
                if isinstance(step, str):
                    yield step
                else:
                    fit = step
            messages, max_tokens, truncation_line = fit
            request_kwargs["max_tokens"] = max_tokens
            if truncation_line:
                yield truncation_line
        if self.before_send is not None:
            messages = self.before_send(messages)
        if self._reply_limit is not None:
            # Sized from this round's fitted prompt: a replayed summary shrinks it, tool results grow it.
            request_kwargs["max_tokens"] = self._reply_limit(messages, tools)
        self.sent_messages = messages

        def _send(
            messages: list[dict[str, Any]],
            request_kwargs: dict[str, Any],
            tools = tools,
            tool_choice = tool_choice,
        ):
            # Re-derived per turn: a last tool/user message must not resume an assistant turn.
            continue_final_message = bool(self._continue_final_message) and bool(
                messages
                and isinstance(messages[-1], dict)
                and messages[-1].get("role") == "assistant"
            )
            self.prefilled_thought_closers = ()
            if self._thought_closers_for is not None and not (
                continue_final_message and self._client.provider_type in CONTINUATION_FLAG_PROVIDERS
            ):

                def on_prompt(body):
                    if not body.get("continue_final_message"):
                        self.prefilled_thought_closers = self._thought_closers_for(body)

                request_kwargs = {**request_kwargs, "on_prompt": on_prompt}
            if tools and self.grammar_tools:
                request_kwargs = {**request_kwargs, "grammar_tools": self.grammar_tools}
            if self._hosted_tool_kwargs is not None:
                request_kwargs = {
                    **request_kwargs,
                    **self._hosted_tool_kwargs(request_kwargs.get("enabled_tools")),
                }
            lines = self._client.stream_chat_completion(
                messages = messages,
                model = self._model,
                tools = tools,
                tool_choice = tool_choice,
                continue_final_message = continue_final_message,
                **request_kwargs,
            )
            # Managed FastFlowLM reports its own speeds; Anthropic and Copilot usage cannot split thinking from the reply.
            if getattr(self._client, "_managed_loopback", False) or getattr(
                self._client, "folds_unseen_reasoning", False
            ):
                return lines
            return with_studio_timings(lines)

        async def _recover(send_tools = tools, send_choice = tool_choice):
            if self.prompt_usage is not None:
                self.prompt_usage.prefix = None
            fit = None
            async for step in _fit_steps(self._overflow_refitter(unfitted, send_tools)):
                if not isinstance(step, str):
                    fit = step
            if fit is None or fit[0] is None:
                return None
            refit_messages, max_tokens, truncation_line = fit
            if self.before_send is not None:
                refit_messages = self.before_send(refit_messages)
            if self._reply_limit is not None:
                # The refit sizes the reply from the request's window, not the smaller one served.
                max_tokens = self._reply_limit(refit_messages, send_tools)
            self.sent_messages = refit_messages

            async def _resend():
                if truncation_line:
                    yield truncation_line
                async for line in _send(
                    refit_messages,
                    {**request_kwargs, "max_tokens": max_tokens},
                    tools = send_tools,
                    tool_choice = send_choice,
                ):
                    yield line

            return _resend

        async def _withdraw_tools():
            if self.prompt_usage is not None:
                self.prompt_usage.prepare(self._client, self._model, None, None)
            fit = None
            async for step in _fit_steps(self._tools_refused_refitter(unfitted)):
                if not isinstance(step, str):
                    fit = step
            if fit is None or fit[0] is None:
                return None
            self._tools_withdrawn = True
            refit_messages, max_tokens, truncation_line = fit
            if self.before_send is not None:
                refit_messages = self.before_send(refit_messages)
            if self._reply_limit is not None:
                max_tokens = self._reply_limit(refit_messages, None)
            self.sent_messages = refit_messages
            resend_kwargs = {**request_kwargs, "max_tokens": max_tokens}

            async def _resend():
                if truncation_line:
                    yield truncation_line

                def first():
                    return _send(refit_messages, resend_kwargs, tools = None, tool_choice = None)

                # A server smaller than the estimate can still refuse the tool-free prompt as too long.
                resent = (
                    stream_with_overflow_retry(first, lambda: _recover(None, None))
                    if self._overflow_refitter is not None
                    else first()
                )
                async for line in resent:
                    yield line

            return _resend

        def _start():
            if self._overflow_refitter is not None:
                return stream_with_overflow_retry(lambda: _send(messages, request_kwargs), _recover)
            return _send(messages, request_kwargs)

        if tools and self._tools_refused_refitter is not None:
            upstream = stream_with_overflow_retry(_start, _withdraw_tools, sse_line_refuses_tools)
        else:
            upstream = _start()
        try:
            async for line in upstream:
                yield line
        finally:
            aclose = getattr(upstream, "aclose", None)
            if aclose is not None:
                with contextlib.suppress(RuntimeError, GeneratorExit, StopAsyncIteration):
                    await aclose()

    @staticmethod
    async def _cancellable(
        upstream: AsyncIterator[str], cancel_event: threading.Event
    ) -> AsyncIterator[str]:
        """Races each read against cancel_event; do not aclose() here, it raises generator already executing."""
        iterator = upstream.__aiter__()
        watcher = asyncio.ensure_future(_await_cancel(cancel_event))
        try:
            while not cancel_event.is_set():
                read = asyncio.ensure_future(iterator.__anext__())
                try:
                    await asyncio.wait({read, watcher}, return_when = asyncio.FIRST_COMPLETED)
                except BaseException:
                    read.cancel()
                    raise
                if not read.done():
                    read.cancel()
                    with contextlib.suppress(BaseException):
                        await read
                    return
                try:
                    line = read.result()
                except StopAsyncIteration:
                    return
                yield line
        finally:
            watcher.cancel()
            # Teardown path: the route or loop closing this generator still reaches the provider stream here.
            aclose = getattr(upstream, "aclose", None)
            if aclose is not None:
                with contextlib.suppress(RuntimeError, GeneratorExit, StopAsyncIteration):
                    await aclose()
