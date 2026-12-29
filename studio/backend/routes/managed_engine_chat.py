# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Native managed-engine tool calls and Studio's shared execution loop."""

from core.inference.tool_budget import DEFAULT_MAX_TOOL_CALLS_PER_MESSAGE
import asyncio
import json
import threading
import time
import uuid
from contextlib import aclosing

import httpx
from fastapi import HTTPException
from fastapi.responses import JSONResponse

from core.inference import usage_cap
from core.inference.engine_transport import engine_messages, engine_request_timeout
from core.inference.engine_specs import is_managed_engine
from core.inference.inference_gate import gated_async_client
from core.inference.managed_engine import (
    chat_template_kwargs_for_probe,
    fold_reasoning_into_answer,
    generation_prompt_thought_closers,
)
from core.inference.passthrough_healing import (
    OpenAIChunkHealer,
    OpenAISSEHealer,
    client_tool_call_id,
    heal_gate,
    heal_openai_message,
    native_tool_format_for_parser,
)
from core.inference.external_provider import with_studio_timings
from core.inference.http_stream import closing_response_lines
from core.inference.studio_tool_loop import ToolLoopPolicy, ToolLoopRun, stream_with_studio_tools
from utils.api_errors import openai_error_body
from utils.live_replies_prompt import PYTHON_PAGE, live_replies_prompt


class ManagedToolTransport:
    heals_text_tool_calls = True
    sanitizes_provider_frames = False
    before_send = None

    def __init__(
        self,
        client,
        engine,
        body,
        *,
        preserve_thinking = None,
        message_fitter = None,
        continuing = False,
        reply_cap = None,
        native_tool_format = None,
        thought_template = None,
    ):
        self.client, self.engine, self.body = client, engine, body
        self.native_tool_format = native_tool_format
        self._thought_template = thought_template
        self._continuing = continuing
        self._preserve_thinking = preserve_thinking
        self._message_fitter = message_fitter
        self._reply_cap = reply_cap
        # The tool loop keeps a turn's reasoning_content on the assistant message only when asked.
        self.preserves_reasoning = bool(engine.reasoning_parser and preserve_thinking)

    def thought_closers(self, body, continuing):
        if continuing:
            return ()
        return generation_prompt_thought_closers(
            self._thought_template,
            messages = body["messages"],
            tools = body.get("tools"),
            template_kwargs = chat_template_kwargs_for_probe(body),
        )

    def stream(self, *, messages, tools, tool_choice, cancel_event):
        return with_studio_timings(
            self._stream(
                messages = messages,
                tools = tools,
                tool_choice = tool_choice,
                cancel_event = cancel_event,
            )
        )

    @usage_cap.meters_chat_lines(usage_cap.LOCAL)
    async def _stream(self, *, messages, tools, tool_choice, cancel_event):
        from routes import inference as api

        truncation_line = max_tokens = None
        if self._message_fitter is not None:
            messages, max_tokens, truncation_line = await self._message_fitter(messages, tools)
        if self.before_send is not None:
            messages = self.before_send(messages)
        body = {
            **self.body,
            "messages": self.engine.replay_reasoning(
                engine_messages(messages), self._preserve_thinking
            ),
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if getattr(self.engine, "prompt_progress", False):
            body["return_progress"] = True
        if max_tokens:
            body["max_tokens"] = max_tokens
        continuing = self._continuing and messages[-1].get("role") == "assistant"
        if continuing:
            self.engine.continue_final_message(body)
        if tools:
            body["tools"] = tools
            body["tool_choice"] = tool_choice if tool_choice is not None else "auto"
        else:
            body.pop("tools", None)
            body.pop("tool_choice", None)
        self.prefilled_thought_closers = self.thought_closers(body, continuing)
        if truncation_line:
            yield truncation_line
        if self._reply_cap is not None:
            await self._reply_cap(body)
        if cancel_event.is_set():
            return
        async with self.client.stream(
            "POST",
            self.engine.base_url + "/v1/chat/completions",
            headers = self.engine.headers,
            json = body,
        ) as response:
            if response.status_code != 200:
                await response.aread()
                raise api._openai_passthrough_error(response.status_code, response.text)
            lines = closing_response_lines(response)
            try:
                async for line in lines:
                    if cancel_event.is_set():
                        return
                    if line.startswith("data:"):
                        yield _as_answer(line) if continuing else _with_reasoning_content(line)
            finally:
                await lines.aclose()


def _as_answer(line: str) -> str:
    try:
        event = json.loads(line[5:])
    except ValueError:
        return line
    for choice in event.get("choices") or () if isinstance(event, dict) else ():
        if isinstance(choice, dict) and isinstance(choice.get("delta"), dict):
            fold_reasoning_into_answer(choice["delta"])
    return "data: " + json.dumps(event)


def _with_reasoning_content(line: str) -> str:
    """vLLM 0.11+ streams thinking as ``reasoning``; Studio's readers take ``reasoning_content``."""
    if '"reasoning"' not in line:
        return line
    try:
        event = json.loads(line[5:])
    except ValueError:
        return line
    changed = False
    for choice in event.get("choices") or () if isinstance(event, dict) else ():
        delta = choice.get("delta") if isinstance(choice, dict) else None
        if isinstance(delta, dict) and "reasoning" in delta:
            reasoning = delta.pop("reasoning")
            if isinstance(reasoning, str) and not delta.get("reasoning_content"):
                delta["reasoning_content"] = reasoning
            changed = True
    return "data: " + json.dumps(event) if changed else line


def _message_fitter(
    payload,
    engine,
    public,
    tools,
    studio_loop = False,
):
    """Fit the rendered tool conversation to the managed engine's context window."""
    from routes import inference as api

    if (
        not is_managed_engine(getattr(engine, "engine", None))
        or api._rolling_context_policy(payload) is None
        or not engine.context
    ):
        return None
    limit = api._effective_max_tokens(payload)
    capped = bool(limit) and 0 < limit < engine.context
    # A window-sized cap would reserve half the window; prompt_budget already keeps reply room.
    fit_payload = payload.model_copy(
        update = {
            "context_window": engine.context,
            "compaction_threshold": min(api._EXTERNAL_COMPACTION_THRESHOLD_MAX, engine.context),
            "max_tokens": limit if capped else None,
            "max_completion_tokens": None,
        }
    )
    continuing = api._continue_final_message(payload)

    def counter(sent_tools):
        estimate = api._external_token_counter(fit_payload, sent_tools)

        def count_tokens(messages):
            if not _has_image(messages):
                try:
                    return engine.count_tokens(
                        messages,
                        tools = sent_tools,
                        enable_thinking = payload.enable_thinking,
                        reasoning_effort = payload.reasoning_effort,
                        preserve_thinking = payload.preserve_thinking,
                        continue_final_message = continuing,
                    )[0]
                except (httpx.HTTPError, RuntimeError, ValueError, KeyError, TypeError):
                    pass
            return estimate(messages)

        return count_tokens

    # Recall uses the original branch, even on later tool-loop passes.
    branch: list = []
    refits: dict = {}
    tool_loop = studio_loop and not api._tool_calls_are_disabled(payload)

    # A deferred MCP search loads schemas mid-turn, so each pass is fitted with the tools it sends.
    async def fit(messages, sent_tools = None):
        sent_tools = sent_tools or tools
        if not branch:
            branch.extend(messages)
        fitted, truncation, max_tokens = await asyncio.to_thread(
            api._fit_external_context,
            messages,
            fit_payload,
            tools = sent_tools,
            count_tokens = counter(sent_tools),
            branch = branch,
            tool_loop = tool_loop,
            refits = refits,
        )
        line = None
        if truncation and truncation.get("dropped_messages"):
            line = api._context_truncated_sse_chunk(
                "chatcmpl-" + uuid.uuid4().hex[:12], public, truncation
            ).rstrip("\n")
        return fitted, max_tokens if capped else None, line

    return fit


def _has_image(messages) -> bool:
    return any(
        isinstance(part, dict) and part.get("type") == "image_url"
        for message in messages
        if isinstance(message, dict) and isinstance(message.get("content"), list)
        for part in message["content"]
    )


def _with_model(line: str, public: str) -> str:
    if not line.startswith("data:") or '"model"' not in line:
        return line
    try:
        event = json.loads(line[5:])
    except ValueError:
        return line
    if not isinstance(event, dict) or event.get("model") in (None, public):
        return line
    event["model"] = public
    return "data: " + json.dumps(event)


async def managed_tool_chat(
    payload,
    request,
    backend,
    messages,
    system_prompt,
    monitor_id,
    *,
    promoted_image_parts = (),
):
    from routes import inference as api
    from state.tool_policy import get_tool_policy
    from core.inference.sse_control_frames import is_sse_error, sanitize_provider_sse_line

    info = backend.models.get(backend.active_model_name, {})
    # Memory can still supply facts to a model that cannot execute its update tool.
    tools_on = bool(
        api._effective_enable_tools(payload)
        if info.get("supports_tools")
        else api._base_enable_tools(payload)
    )
    ui_events = api._ui_stream_events_enabled(request)
    if tools_on and not api._launcher_tool_default_applies(payload, ui_events):
        tools_on = False
    if api._response_format_constrains_decoding(
        payload
    ) and not api._explicit_studio_tool_loop_requested(payload):
        tools_on = False
    if payload.tool_choice == "none":
        tools_on = False
    mcp_on = (
        payload.tool_choice != "none"
        and bool(payload.mcp_enabled)
        and get_tool_policy() is not False
    )
    has_history = any(m.role == "tool" or m.tool_calls for m in payload.messages)
    # tool_choice "none" without tool turns needs no tool parser.
    idle_catalog = payload.tool_choice == "none" and not has_history
    client_tools = None if idle_catalog and not info.get("supports_tools") else payload.tools
    if not (tools_on or mcp_on or client_tools or has_history):
        return None

    def reject(message):
        api.api_monitor.fail(monitor_id, message)
        return HTTPException(status_code = 400, detail = message)

    if not info.get("supports_tools"):
        raise reject(
            "No native tool parser is configured for this model's chat template. Use Default for tool calling with this model."
        )
    if tools_on or mcp_on:
        from core.inference.tools import set_mcp_listing_context_tokens
        set_mcp_listing_context_tokens(
            backend._managed_engine.context,
            payload.thread_id,
            payload.messages,
            payload.tool_choice,
            getattr(payload, "mcp_image", None),
        )
    has_live_guide = live_replies_prompt(payload) in (system_prompt or "")
    tools = (
        await api._select_request_tools(
            payload,
            tools_on = tools_on,
            mcp_allowed = mcp_on,
            guide_known = has_live_guide,
            supports_vision = bool(info.get("is_vision")),
            ui_events = ui_events,
            encoder = await asyncio.to_thread(
                api._loaded_model_type, backend.active_model_name, info
            ),
            window = backend._managed_engine.context,
        )
        if tools_on or mcp_on
        else []
    )
    if tools and api._wants_multiple_choices(payload):
        raise reject("Multiple choices are unavailable when Unsloth executes tools.")
    if tools and api._response_format_constrains_decoding(payload):
        # The tool loop never forwards response_format; refuse rather than violate it (as GGUF does).
        message = (
            "response_format is not supported with Unsloth tool execution; send the request "
            "without enable_tools or mcp_enabled to use guided decoding."
        )
        api.api_monitor.fail(monitor_id, message)
        raise HTTPException(
            status_code = 400,
            detail = openai_error_body(
                message, status = 400, code = "unsupported_parameter", param = "response_format"
            ),
        )
    if tools:
        api._reject_confirm_gate_without_channel(
            payload, ui_events, monitor_id, api._catalog_names(tools)
        )
    selected = tools or payload.tools or []
    heal_allowed = (
        None
        if tools
        else heal_gate(
            payload.auto_heal_tool_calls,
            payload.tools,
            payload.tool_choice,
            response_format = api._extract_response_format(payload),
        )
    )
    heal_native = native_tool_format_for_parser(info.get("engine_tool_parser"))
    from core.inference.chat_template_helpers import forced_tool_name

    forced = forced_tool_name(payload.tool_choice)
    if forced and forced not in api._catalog_names(selected):
        raise reject(f"Tool '{forced}' is not enabled.")
    messages = api._set_or_prepend_system_message(messages, system_prompt)
    if tools:
        nudge = api._build_tool_action_nudge(
            tools = tools,
            model_name = backend.active_model_name,
            full_access = bool(payload.bypass_permissions),
            user_folder = await api._tools_run_in_user_folder(payload, tools),
        )
        nudge = await api._apply_rag_nudge(nudge, tools, rag_scope = payload.rag_scope)
        if not api._tool_calls_are_disabled(payload):
            nudge = api._apply_compaction_nudge(nudge, tools, payload = payload)
        # The guide was written before the tools were known, so its line about Python goes here.
        if has_live_guide and api._python_saves_live_pages(payload, request, tools):
            nudge = "\n\n".join(filter(None, (nudge, PYTHON_PAGE)))
        if nudge:
            messages = api._append_to_system_message(messages, nudge)
    try:
        messages = engine_messages(messages)
    except ValueError as exc:
        raise reject(str(exc)) from exc
    engine = backend._managed_engine
    # Serves config.identifier (a local path for directory loads); clients get the same public id.
    public = api._orchestrator_public_model_id(backend) or engine.model
    messages = engine.replay_reasoning(messages, payload.preserve_thinking)
    body = {
        "model": engine.model,
        "messages": messages,
        **engine.reasoning_fields(
            payload.enable_thinking, payload.reasoning_effort, payload.preserve_thinking
        ),
    }
    for key in (
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "repetition_penalty",
        "presence_penalty",
        "frequency_penalty",
        "seed",
        "logit_bias",
        "parallel_tool_calls",
        "n",
    ):
        value = getattr(payload, key, None)
        if value is not None:
            body[key] = value
    stop = api._normalize_stop_sequences(payload.stop)
    if stop:
        body["stop"] = stop
    limit = api._effective_max_tokens(payload)
    if limit and 0 < limit < engine.context:
        body["max_tokens"] = limit
    if payload.tools and not tools:
        body["tools"] = payload.tools
    if payload.tool_choice is not None and not tools:
        body["tool_choice"] = payload.tool_choice
    response_format = api._response_format_beside_tools(payload, tools or payload.tools)
    if response_format is not None:
        body["response_format"] = response_format
    continuing = api._continue_final_message(payload)
    template = getattr(engine, "served_template", None) or getattr(engine, "thought_template", None)
    thinking = {
        "enable_thinking": payload.enable_thinking,
        "reasoning_effort": payload.reasoning_effort,
        "preserve_thinking": payload.preserve_thinking,
    }

    async def cap_reply(request_body):
        # As in ManagedEngine.generate, an image prompt is left to the engine to judge.
        if request_body.get("max_tokens") and not _has_image(request_body["messages"]):
            request_body["max_tokens"] = await asyncio.to_thread(
                engine._reply_cap_in_window,
                request_body["messages"],
                "",
                request_body["max_tokens"],
                thinking,
                request_body.get("tools"),
            )

    loaded_mcp_tools = ()
    if tools:
        from core.inference.tools import mcp_restored_names
        loaded_mcp_tools = mcp_restored_names(messages, tools, engine.context)
    cancel = api._chat_cancel_event(request)
    completion_id = "chatcmpl-" + uuid.uuid4().hex[:12]
    tracker = api._TrackedCancel.for_payload(
        cancel, payload, payload.cancel_id, payload.session_id, completion_id
    )
    tracker.__enter__()

    async def events():
        client = gated_async_client(trust_env = False, timeout = engine_request_timeout())
        watcher = asyncio.create_task(
            api._await_cancel_or_disconnect_then_close_client(
                cancel_event = cancel, request = request, client = client
            )
        )
        transport = ManagedToolTransport(
            client,
            engine,
            body,
            preserve_thinking = payload.preserve_thinking,
            message_fitter = _message_fitter(
                payload, engine, public, tools or payload.tools, studio_loop = bool(tools)
            ),
            continuing = continuing,
            reply_cap = cap_reply,
            native_tool_format = heal_native,
            thought_template = template if heal_allowed or tools else None,
        )
        stripper = api.ServerToolCallStripper()
        prefill_relay = api._ExternalPrefillRelay(
            ui_events, bool((payload.model_extra or {}).get("return_progress"))
        )
        stream = None
        failed = False
        try:
            if tools:
                stream = stream_with_studio_tools(
                    transport,
                    run = ToolLoopRun(
                        messages = messages,
                        session_id = payload.session_id,
                        thread_id = payload.thread_id,
                        model = engine.model,
                        tool_choice = payload.tool_choice,
                        supports_vision = bool(info.get("is_vision")),
                        promoted_image_parts = promoted_image_parts,
                        continue_final_message = continuing,
                        loaded_mcp_tools = loaded_mcp_tools,
                    ),
                    policy = ToolLoopPolicy(
                        tools = tools,
                        max_calls = payload.max_tool_calls_per_message
                        if payload.max_tool_calls_per_message is not None
                        else DEFAULT_MAX_TOOL_CALLS_PER_MESSAGE,
                        timeout = payload.tool_call_timeout or 300,
                        permission_mode = payload.permission_mode or "auto",
                        sandbox_level = payload.sandbox_level,
                        confirm_calls = api._permission_mode_confirm(payload)
                        or api._off_mode_sandbox_gate(payload, ui_events),
                        bypass_permissions = bool(payload.bypass_permissions),
                        rag_scope = payload.rag_scope,
                        website_policy = getattr(payload, "_website_policy", None),
                        auto_heal = payload.auto_heal_tool_calls,
                        nudge_tool_calls = payload.nudge_tool_calls,
                        deduplicate_tool_calls = payload.deduplicate_tool_calls,
                        on_withheld_tool_call = None if ui_events else stripper.arm,
                        on_provider_turn_end = None if ui_events else stripper.end_turn,
                    ),
                    cancel_event = cancel,
                )
            elif not payload.stream:
                request_body = {**body, "stream": False}
                truncation_line = None
                if transport._message_fitter is not None:
                    fitted, max_tokens, truncation_line = await transport._message_fitter(messages)
                    request_body["messages"] = engine.replay_reasoning(
                        engine_messages(fitted), payload.preserve_thinking
                    )
                    if max_tokens:
                        request_body["max_tokens"] = max_tokens
                await cap_reply(request_body)
                if continuing:
                    engine.continue_final_message(request_body)
                thought_closers = transport.thought_closers(request_body, continuing)
                async with usage_cap.ModelCall(usage_cap.LOCAL, request_body) as metered:
                    response = metered.read_response(
                        await client.post(
                            engine.base_url + "/v1/chat/completions",
                            headers = engine.headers,
                            json = request_body,
                        )
                    )
                if response.status_code != 200:
                    raise api._openai_passthrough_error(response.status_code, response.text)
                data = response.json()
                if isinstance(data, dict) and "model" in data:
                    data["model"] = public
                for choice in data.get("choices") or () if isinstance(data, dict) else ():
                    message = choice.get("message") if isinstance(choice, dict) else None
                    if continuing and isinstance(message, dict):
                        fold_reasoning_into_answer(message)
                    if isinstance(message, dict) and "reasoning" in message:
                        reasoning = message.pop("reasoning")
                        if isinstance(reasoning, str) and not message.get("reasoning_content"):
                            message["reasoning_content"] = reasoning
                    if isinstance(message, dict) and heal_allowed:
                        if heal_openai_message(
                            message,
                            heal_allowed,
                            payload.tools,
                            allow_incomplete = choice.get("finish_reason") != "length",
                            native = heal_native,
                            prefilled_thought_closers = thought_closers,
                        ):
                            for call in message["tool_calls"]:
                                call["id"] = client_tool_call_id(call["id"])
                            if choice.get("finish_reason") == "stop":
                                choice["finish_reason"] = "tool_calls"
                    if isinstance(message, dict) and payload.parallel_tool_calls is False:
                        calls = message.get("tool_calls")
                        if isinstance(calls, list) and len(calls) > 1:
                            message["tool_calls"] = calls[:1]
                if truncation_line and isinstance(data, dict):
                    data["context_truncated"] = json.loads(truncation_line[5:])["context_truncated"]
                api._monitor_openai_chunk(monitor_id, data, streaming = False)
                yield data
                return
            else:
                stream = transport.stream(
                    messages = messages,
                    tools = payload.tools,
                    tool_choice = payload.tool_choice,
                    cancel_event = cancel,
                )
                if heal_allowed:
                    stream = api._heal_upstream_sse(
                        stream,
                        lambda: OpenAISSEHealer(
                            OpenAIChunkHealer(
                                heal_allowed,
                                payload.tools,
                                native = heal_native,
                                parallel_tool_calls = payload.parallel_tool_calls,
                                model = public,
                                created = int(time.time()),
                                chunk_id = f"chatcmpl-{uuid.uuid4().hex}",
                                skip_leading_think = True,
                                prefilled_thought_closers = transport.prefilled_thought_closers,
                            )
                        ),
                    )
            async for line in stream:
                if not tools:
                    line = sanitize_provider_sse_line(line)
                    if line is None:
                        continue
                if api._openai_sse_status(monitor_id, line) == "error":
                    failed = True
                progress_events = prefill_relay.replace(line)
                if progress_events is not None:
                    for event in progress_events:
                        yield _with_model(event.rstrip("\n"), public)
                    continue
                if not ui_events and api.is_ui_control_sse_line(line):
                    yield ": keep-alive"
                    continue
                if tools and not ui_events:
                    line = stripper.strip(line)
                    if line is None:
                        continue
                if (
                    payload.stream
                    and not api._wants_stream_usage(payload)
                    and api._is_openai_usage_only_sse(line)
                ):
                    continue
                yield _with_model(line, public)
            # The loop can end without opening the turn a withheld call promised; flush the owed terminal chunk.
            owed = stripper.owed_terminal_chunk()
            if owed is not None and not failed:
                yield _with_model(owed, public)
        except asyncio.CancelledError:
            cancel.set()
            raise
        except Exception as exc:
            if cancel.is_set():
                raise asyncio.CancelledError() from exc
            failed = True
            api.api_monitor.fail(monitor_id, "Engine tool request failed.")
            raise
        finally:
            try:
                if stream is not None:
                    await stream.aclose()
            finally:
                try:
                    await api._stop_local_disconnect_cancel_watcher(watcher)
                    await client.aclose()
                finally:
                    try:
                        if not failed:
                            api.api_monitor.finish(
                                monitor_id, "cancelled" if cancel.is_set() else "completed"
                            )
                    finally:
                        tracker.__exit__(None, None, None)

    if payload.stream:

        async def unstarted_cleanup():
            cancel.set()
            try:
                api.api_monitor.finish(monitor_id, "cancelled")
            finally:
                tracker.__exit__(None, None, None)

        async def sse():
            stream = events()
            try:
                async for line in stream:
                    yield line + "\n\n"
            except HTTPException as exc:
                yield api._openai_stream_error_sse(api._openai_http_error_chunk(exc))
            except Exception:
                yield api._openai_stream_error_sse(
                    {"error": {"message": "Engine tool request failed."}}
                )
            finally:
                await stream.aclose()

        return api._SameTaskStreamingResponse(
            sse(),
            media_type = "text/event-stream",
            headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            unstarted_cleanup = unstarted_cleanup,
        )

    result = {
        "id": completion_id,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": public,
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": ""}, "finish_reason": "stop"}
        ],
    }
    async with aclosing(events()) as stream:
        async for line in stream:
            if isinstance(line, dict):
                return JSONResponse(line)
            if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                continue
            try:
                event = json.loads(line[5:])
            except json.JSONDecodeError:
                continue
            if not isinstance(event, dict):
                continue
            if is_sse_error(event.get("error")):
                raise HTTPException(status_code = 502, detail = event)
            if event.get("usage"):
                result["usage"] = event["usage"]
            if event.get("context_truncated"):
                result["context_truncated"] = event["context_truncated"]
            message = result["choices"][0]["message"]
            for choice in event.get("choices", []):
                if not isinstance(choice, dict):
                    continue
                delta = choice.get("delta") or {}
                message["content"] += delta.get("content") or ""
                if delta.get("reasoning_content"):
                    message["reasoning_content"] = (
                        message.get("reasoning_content", "") + delta["reasoning_content"]
                    )
                if choice.get("finish_reason"):
                    result["choices"][0]["finish_reason"] = choice["finish_reason"]
    return JSONResponse(result)


async def managed_engine_completions(request, current_subject, backend, body):
    from routes import inference as api
    from core.inference.llama_keepwarm import mark_response_failed

    engine = backend._managed_engine
    public = api._orchestrator_public_model_id(backend) or engine.model
    stream = bool(body.get("stream"))
    include_usage = bool((body.get("stream_options") or {}).get("include_usage"))
    upstream = {**body, "model": engine.model}
    limit = body.get("max_tokens")
    if isinstance(limit, int) and limit > 0 and isinstance(body.get("prompt"), str):
        upstream["max_tokens"] = await asyncio.to_thread(
            engine._completion_cap_in_window, body["prompt"], limit
        )
    if stream:
        # Always asked for so the monitor counts tokens; dropped again unless the caller opted in.
        upstream["stream_options"] = {**(body.get("stream_options") or {}), "include_usage": True}
    monitor_id = api.api_monitor.start(
        endpoint = request.url.path,
        via_api_key = api._request_used_api_key(request),
        method = request.method,
        model = public,
        prompt = api._flatten_monitor_prompt(body.get("prompt", "")),
        context_length = engine.context,
        subject = current_subject,
    )
    cancel = threading.Event()
    tracker = api._TrackedCancel(cancel, model = public, kind = "completions")
    tracker.__enter__()
    client = gated_async_client(trust_env = False, timeout = engine_request_timeout())
    watcher = asyncio.create_task(
        api._await_cancel_or_disconnect_then_close_client(
            cancel_event = cancel, request = request, client = client
        )
    )
    scope = getattr(request, "scope", None)

    async def close():
        try:
            await api._stop_local_disconnect_cancel_watcher(watcher)
            await client.aclose()
        finally:
            tracker.__exit__(None, None, None)

    url = engine.base_url + "/v1/completions"
    try:
        async with usage_cap.ModelCall(usage_cap.LOCAL, upstream) as metered:
            if stream:
                response = metered.follow(
                    await client.send(
                        client.build_request("POST", url, headers = engine.headers, json = upstream),
                        stream = True,
                    )
                )
                if response.status_code != 200:
                    await response.aread()
            else:
                response = metered.read_response(
                    await client.post(url, headers = engine.headers, json = upstream)
                )
    except asyncio.CancelledError:
        cancel.set()
        await close()
        api.api_monitor.finish(monitor_id, "cancelled")
        raise
    except Exception as exc:
        await close()
        if cancel.is_set():
            mark_response_failed(scope)
            api.api_monitor.finish(monitor_id, "cancelled")
            raise HTTPException(status_code = 499, detail = "Request cancelled.") from exc
        api.api_monitor.fail(monitor_id, api._friendly_error(exc))
        raise
    if response.status_code != 200:
        await close()
        api.api_monitor.fail(monitor_id, response.text[:500])
        raise api._openai_passthrough_error(response.status_code, response.text)

    if not stream:
        await close()
        data = response.json()
        if isinstance(data, dict) and "model" in data:
            data["model"] = public
        try:
            api._monitor_openai_chunk(monitor_id, data, engine.context)
        except Exception:
            pass
        api.api_monitor.finish(monitor_id)
        return JSONResponse(data)

    async def relay():
        lines = closing_response_lines(response)
        try:
            async for line in lines:
                if not line.startswith("data:"):
                    continue
                if api._openai_sse_status(monitor_id, line, engine.context) == "error":
                    mark_response_failed(scope)
                out = api._cmpl_stream_event_out(_with_model(line, public).encode(), include_usage)
                if out is not None:
                    yield out + b"\n\n"
            if cancel.is_set():
                mark_response_failed(scope)
                api.api_monitor.finish(monitor_id, "cancelled")
            else:
                api.api_monitor.finish(monitor_id)
        except asyncio.CancelledError:
            cancel.set()
            api.api_monitor.finish(monitor_id, "cancelled")
            raise
        except Exception as exc:
            mark_response_failed(scope)
            if cancel.is_set():
                api.api_monitor.finish(monitor_id, "cancelled")
                return
            api.api_monitor.fail(monitor_id, api._friendly_error(exc))
            yield api._openai_stream_error_sse_bytes(api._openai_stream_error_chunk(exc))
        finally:
            try:
                await lines.aclose()
            finally:
                await close()

    async def unstarted_cleanup():
        cancel.set()
        try:
            # close() releases the active-generation entry even when aclose fails.
            try:
                await response.aclose()
            finally:
                await close()
        finally:
            api.api_monitor.finish(monitor_id, "cancelled")

    return api._sse_streaming_response(
        relay(), unstarted_cleanup = unstarted_cleanup, monitor_id = monitor_id
    )
