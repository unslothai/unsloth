# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Unsloth-owned tool execution loop, shared by every external provider transport.

The loop owns the parts that do not depend on how bytes reach the provider: turn cycling, the tool
budget, the approval handshake, local execution through ``execute_tool``, and the conversation
replay that carries results back. A ``ToolLoopTransport`` supplies the one thing that does differ,
an async iterator of OpenAI-shaped SSE lines for one turn. Two transports exist: ``CodexTransport``
(the ChatGPT subscription, which speaks its own app-server protocol) and ``OAICompatTransport``
(everything routed through ``ExternalProviderClient``, which already normalises Anthropic, Gemini
and the Responses API into OpenAI chunk shape).

Self-hosted models frequently write tool calls as text rather than emitting structured
``delta.tool_calls``. A transport that sets ``heals_text_tool_calls`` gets the content stream routed
through ``StreamToolCallHealer``, the same bounded buffer the client-tool passthrough uses: only a
trailing partial-signal window or a suspected tool block is ever withheld, and a block that cannot
become a declared call flushes verbatim. Nothing here invents a cap on how much model output may be
held.

Origins. This file is assembled out of four contributor PRs rather than written from scratch, and
the squash merge of #8665 did not carry their authorship, so it is recorded here. #8626 (khalidejaz)
contributed the registry capability and the hidden-entry exposure, including the
``provider_runs_local_tools()`` name ``providers.py`` still uses. #8630 (mahiatlinux) contributed
most of the loop internals below: the user-turn append, the tool-stream advance and drain, usage
merging, the approval flush delay, the budget-exhausted nudge, and the streamed tool-name rule that
llama-server forced, plus the browser testing against a control worktree that caught a truncated
turn discarding a healed call along with the text describing it. #7805 (Etherll) contributed the
hosted-provider reach, and #7330 (Souravrajvi0) the original OpenAI-compatible framing.

Two ideas from those PRs were deliberately not taken, which is worth knowing before anyone
re-derives them: the per-connection opt-in from #8630 and the ``studio_tool_execution`` column from
#7805. #8665 shipped a static disclosure instead, while widening the capability from four
self-hosted types to thirteen.
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import os
import queue
import threading
import time
import urllib.parse

from dataclasses import dataclass, field
from functools import partial
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any, Protocol

from core.inference import tools as tools_module
from core.inference.chat_template_helpers import append_assistant_turn, forced_tool_name
from core.inference.context_window import (
    _reply_floor,
    estimate_messages_tokens_conservative,
    messages_without_unpriced_media,
    tool_result_budget,
)
from core.inference.passthrough_healing import StreamToolCallHealer, heal_gate, nudge_enabled
from core.inference.sse_control_frames import is_sse_error, sanitize_provider_sse_line
from core.inference.subagents import SUBAGENT_TOOL_NAME
from core.inference.tool_call_parser import (
    MAX_ACT_REPROMPTS,
    is_reprompt_repeat,
    is_short_intent_without_action,
    reprompt_to_act_message,
    strip_tool_markup,
)
from core.inference.mcp_images import append_image_turn as append_mcp_image_turn
from core.inference.mcp_image import note_attached_image


def _append_mcp_images_owned(
    conversation,
    results,
    owned,
    lead = None,
):
    """reserve caller images because remote providers apply the image cap in document order."""
    append_mcp_image_turn(
        conversation,
        results,
        per_result = True,
        owned = owned,
        reserve_caller_images = True,
        **({"lead": lead} if lead else {}),
    )


from core.inference.tool_facts import ASK_USER_TOOL_NAME
from core.inference.tool_loop_controller import (
    UNPARSED_ARGUMENTS_KEY,
    ToolLoopController,
    _reject_json_constant,
    awaiting_approval_status,
    canonical_arguments_text,
    mcp_display_parts,
    provisional_tool_provenance,
    restore_replayed_tool_results,
    with_appended_text,
    strip_result_for_model,
)
from core.inference.tool_tasks import offers_background_tasks
from core.inference.tool_stream_exec import (
    TOOL_HEARTBEAT_INTERVAL_S,
    accepts_kwarg,
    accepts_output_callback,
    search_images_kwargs,
    stream_tool_execution,
)
from core.inference.tools import (
    build_rag_autoinject,
    execute_tool,
    result_reader_for,
    PythonCallAnalyses,
    is_high_risk_tool_call,
    mcp_image_share,
    mcp_image_targets,
    never_needs_approval,
)
from loggers import get_logger
from state.tool_approvals import (
    abort_tool_decision,
    begin_tool_decision,
    decision_reason,
    new_approval_id,
    bind_mcp_approval,
    note_host_access,
    sandbox_paths_for_card,
    wait_tool_decision,
)


_TOOL_BUDGET_EXHAUSTED = (
    "Unsloth did not execute this tool call because the per-message tool-call limit was reached. "
    "Continue with the available results and answer without calling another tool."
)

_TOOL_DISABLED = "Unsloth did not execute this tool call because the tool is disabled."

_TOOL_CANCELLED = (
    "Unsloth stopped this tool call before it returned, so there is no result. "
    "The tool may have already done part of its work."
)

_TOOL_TRUNCATED = (
    "Unsloth did not execute this tool call because the provider stopped mid-call at its "
    "output limit."
)

_TOOL_PROVIDER_FAILED = (
    "Unsloth did not execute this tool call because the provider failed before finishing "
    "its response."
)

logger = get_logger(__name__)

_PROVIDER_RETRY_CODES = frozenset({408, 500, 502, 503, 504, 524, 529})
_PROVIDER_RETRY_TYPES = frozenset({"provider_unavailable", "overloaded_error", "timeout"})
_PROVIDER_RETRY_BASE_S = 2.0
_PROVIDER_RETRY_STATUS = "Waiting for the provider to recover (retry {attempt} of {limit})"


def _provider_retry_limit() -> int:
    try:
        return max(0, int(os.environ.get("UNSLOTH_STUDIO_PROVIDER_RETRIES", "3")))
    except ValueError:
        return 3


def _is_transient_provider_error(error: Any) -> bool:
    if not isinstance(error, dict):
        return False
    try:
        if int(error.get("code")) in _PROVIDER_RETRY_CODES:
            return True
    except (TypeError, ValueError):
        pass
    metadata = error.get("metadata")
    kinds = {error.get("type"), metadata.get("error_type") if isinstance(metadata, dict) else None}
    return not kinds.isdisjoint(_PROVIDER_RETRY_TYPES)


_TOOL_CHOICE_NONE = (
    "Unsloth did not execute this tool call because tool calls are turned off for this request "
    '(tool_choice is "none").'
)

# Card text for a skipped call: the client already drew its card; the long nudge stays in chat.
_TOOL_SKIPPED = {
    "duplicate": "Unsloth did not run this call because an identical one had already completed.",
    "disabled": _TOOL_DISABLED,
    "render_html_repeat": "Unsloth did not run this call because render_html already ran.",
    "schema_needed": "Unsloth did not run this call because its text could not be read exactly. "
    "The model was asked to make it again.",
}

_ASK_USER_SKIPPED = "Unsloth did not show this question because one was already asked."

# Verbatim from the local loops: the last pass answers instead of asking for more.
_BUDGET_EXHAUSTED_NUDGE = (
    "You have used all available tool calls. Based on everything you have found "
    "so far, provide your final answer now. Do not call any more tools."
)

# SSE comment written while a tool blocks, so a proxy cannot idle the stream out.
_SSE_KEEPALIVE = ": keep-alive"

# Separate write so a desktop webview paints Allow / Deny before the tool blocks.
_TOOL_APPROVAL_FLUSH_DELAY_S = 0.05

# A stall after a tool ran costs a re-run on retry, so allow one, as locally.
_MAX_POST_TOOL_REPROMPTS = 1

# Sum usage sub-objects, not overwrite: frontend reads cache slice, pricing reads reasoning slice.
_USAGE_DETAIL_FIELDS = (
    "prompt_tokens_details",
    "completion_tokens_details",
    "cache_creation",
)

_STEP_DONE = object()

# Max URL reads of one batch in flight, one per host.
_WEB_FETCH_CONCURRENCY = 4


def _truncate_for_model(
    text: str,
    limit: int | None = None,
    *,
    joiner: str = "\n",
) -> str:
    """Hold a hosted result to the local result cap, read from tools rather than copied, so a
    lowered UNSLOTH_TOOL_RESULT_MAX_CHARS or Settings > Chat limit applies; a raised one does
    not, as the provider's window is unknown."""
    if limit is None:
        limit = min(tools_module._tool_result_max_chars(), tools_module._MAX_OUTPUT_CHARS)
    if len(text) <= limit:
        return text
    return text[:limit] + f"{joiner}... [truncated, {len(text) - limit} more characters]"


# Cap on a call's label. Small next to the result cap: this is the query or the code, not the output.
_HOSTED_ARGUMENT_MAX_CHARS = 2000


# Provider replay plumbing (Gemini executableCode/thoughtSignature, OpenAI reasoning items),
# never meant for the model.
_HOSTED_ARGUMENT_PLUMBING_KEYS = frozenset({"google", "_server_tool"})


def _carries_image_sentinel(result: str) -> bool:
    """Validated, not matched on sight: a fetched page that merely writes the marker is prose."""
    _, sep, payload = result.rpartition("\n__IMAGES__:")
    if not sep:
        return False
    try:
        images = json.loads(payload)
    except (ValueError, RecursionError):
        return False
    return (
        isinstance(images, list) and bool(images) and all(isinstance(i, str) and i for i in images)
    )


def _hosted_arguments_for_model(arguments: Any) -> dict[str, Any]:
    if not isinstance(arguments, dict):
        return {}
    return {
        key: value
        for key, value in arguments.items()
        if key not in _HOSTED_ARGUMENT_PLUMBING_KEYS and not key.startswith("openai_")
    }


def _append_hosted_replay(message: dict[str, Any], hosted_text: str) -> None:
    """Gemini replays native answer parts, not content; hosted text must be in both or be lost."""
    if not hosted_text:
        return
    content = message.get("content")
    message["content"] = f"{content}\n\n{hosted_text}" if content else hosted_text
    extra = message.get("extra_content")
    google = extra.get("google") if isinstance(extra, dict) else None
    answers = google.get("answer_parts") if isinstance(google, dict) else None
    if not isinstance(answers, list) or not answers:
        return
    lead = "\n\n" if any(isinstance(part, dict) and part.get("text") for part in answers) else ""
    message["extra_content"] = {
        **extra,
        "google": {**google, "answer_parts": [*answers, {"text": f"{lead}{hosted_text}"}]},
    }


# Consecutive turns that asked for a tool but ran none before the loop gives up.
_MAX_FRUITLESS_TURNS = 2


def _sse(payload: dict[str, Any]) -> str:
    return "data: " + json.dumps(payload, separators = (",", ":"))


def _is_done_sentinel(line: str) -> bool:
    return line.startswith("data:") and line[5:].strip() == "[DONE]"


def _chunk_payload(line: str) -> dict[str, Any] | None:
    if not line.startswith("data:"):
        return None
    raw = line[5:].strip()
    if not raw or raw == "[DONE]":
        return None
    try:
        value = json.loads(raw)
    except (TypeError, ValueError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _mint_streamed_card_id(taken: set[str], index: Any) -> str:
    """Card id for an id-less call: tool_call_<delta index>, else lowest free tool_call_<n>, so
    tool_end reaches the drawn card; the replayed id stays call_<round>_<pos>"""
    preferred = (
        f"tool_call_{index}" if isinstance(index, int) and not isinstance(index, bool) else ""
    )
    if preferred and preferred not in taken:
        return preferred
    position = 0
    while f"tool_call_{position}" in taken:
        position += 1
    return f"tool_call_{position}"


def _normalized_call(call: dict[str, Any], fallback_id: str = "") -> dict[str, Any] | None:
    call_id = call.get("id")
    function = call.get("function")
    if not isinstance(function, dict):
        return None
    if not isinstance(call_id, str) or not call_id:
        # Some OpenAI-compatible servers omit the id; mint one rather than drop the call.
        call_id = fallback_id
    if not call_id:
        return None
    name = function.get("name")
    arguments = function.get("arguments", "")
    if not isinstance(name, str) or not name:
        return None
    if not isinstance(arguments, str):
        arguments = json.dumps(arguments)
    try:
        parsed = json.loads(arguments or "{}")
    except (TypeError, ValueError, json.JSONDecodeError):
        parsed = {"_raw": arguments}
    except RecursionError:
        # Deeply nested but valid JSON blows the interpreter's stack rather than failing to decode
        parsed = {"_raw": arguments}
    if not isinstance(parsed, dict):
        parsed = {"value": parsed}
    normalized: dict[str, Any] = {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments or "{}"},
        "arguments": parsed,
    }
    extra = call.get("extra_content")
    if isinstance(extra, dict) and extra:
        normalized["extra_content"] = extra
    return normalized


def _signed_provider_call_for_replay(call: dict[str, Any]) -> dict[str, Any] | None:
    extra = call.get("extra_content")
    google = extra.get("google") if isinstance(extra, dict) else None
    if not isinstance(google, dict) or not google.get("thought_signature"):
        return None
    function = call.get("function")
    if not isinstance(function, dict):
        return None
    return {
        "id": call["id"],
        "type": "function",
        "function": {
            "name": function["name"],
            "arguments": function.get("arguments", ""),
        },
        "extra_content": extra,
    }


def _argument_fragment(value: Any) -> Any:
    """llama-server sends a decoded object for arguments; re-encode as JSON text. Other values pass through untouched, so None still means announced, no arguments."""
    if isinstance(value, (dict, list)):
        try:
            return json.dumps(value, ensure_ascii = False, separators = (",", ":"))
        except (TypeError, ValueError, RecursionError):
            return ""
    return value


def _delta_text(content: Any) -> str:
    """Content parts reduce to their text: only that belongs in the replayed assistant message."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
        return "".join(parts)
    return ""


def _tool_names(tools: list[dict[str, Any]] | None) -> set[str]:
    return {
        name
        for tool in tools or []
        if isinstance(tool, dict)
        and isinstance(tool.get("function"), dict)
        and isinstance((name := tool["function"].get("name")), str)
        and name
    }


class ToolLoopTransport(Protocol):
    """Whether the provider may write tool calls as text instead of delta.tool_calls; Codex never does, a self-hosted GGUF often does."""

    heals_text_tool_calls: bool

    # True if the transport already stripped control vocabulary; sanitizing twice drops its frames.
    sanitizes_provider_frames: bool

    def stream(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        tool_choice: Any,
        cancel_event: threading.Event,
    ) -> AsyncIterator[str]: ...


@dataclass(frozen = True)
class ToolLoopRun:
    """Everything about the request that the loop, not the transport, needs."""

    messages: list[dict[str, Any]]
    session_id: str | None = None
    thread_id: str | None = None
    model: str | None = None
    tool_choice: Any = None
    continue_final_message: bool = False
    supports_vision: bool = False
    # Counted toward the loop's image cap so resumed chats cannot exceed it.
    promoted_image_parts: tuple = ()
    served_window: Callable[[], Awaitable[int | None]] | None = None
    max_tokens: int | None = None
    loaded_mcp_tools: tuple = ()
    # None declares deferred schemas on the wire. An empty exchange keeps the listing fixed.
    mcp_match_exchange: dict | None = None


@dataclass(frozen = True)
class ToolLoopPolicy:
    tools: list[dict[str, Any]]
    max_calls: int
    timeout: int
    permission_mode: str
    confirm_calls: bool
    bypass_permissions: bool
    rag_scope: dict[str, Any] | None
    # None means "follow the process default"; False disables text-form healing.
    auto_heal: bool | None = None
    # None follows UNSLOTH_TOOL_CALL_NUDGE; explicit booleans win.
    nudge_tool_calls: bool | None = None
    # Headerless only; arms ServerToolCallStripper before relaying the chunk that ends a healed turn.
    on_withheld_tool_call: Callable[[], None] | None = None
    # Called when a provider turn ends; headerless only, it clears the stripper withheld-call flag, which the wire may not close if a turn ends on DONE alone.
    on_provider_turn_end: Callable[[], None] | None = None
    # None keeps the request default (on); explicit booleans win.
    deduplicate_tool_calls: bool | None = None
    sandbox_level: str = "high"
    website_policy: dict[str, Any] | None = None
    subagent_spawner: Any = None
    # Subagent loops share the parent's LiveToolPermissions; Full access in either reaches both.
    shared_live_permissions: Any = None


def _result_budget_tokens(
    window: int,
    max_tokens: int | None,
    conversation: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    turn: Any,
    calls: list[dict[str, Any]],
    tool_messages: list[dict[str, Any]],
    call_index: int,
    sent_tools: list[dict[str, Any]] | None = None,
) -> int:
    usage = turn.usage or {}
    if _usage_int(usage, "prompt_tokens") > 0:
        # The server counted the prompt and this turn; only what the batch added since is unpriced.
        held = estimate_messages_tokens_conservative(tool_messages, dense_ascii = True)
        added = [tool for tool in tools or [] if tool not in (sent_tools or [])]
        spent = _pass_context_tokens(usage) + estimate_messages_tokens_conservative(added) + held
    else:
        thread = messages_without_unpriced_media(conversation)
        results = [m for m in (*thread, *tool_messages) if m.get("role") == "tool"]
        rest = [m for m in thread if m.get("role") != "tool"]
        rest.append(
            {
                "role": "assistant",
                "content": "".join(turn.text),
                "reasoning_content": "".join(turn.reasoning),
            }
        )
        replayed = [
            {"name": (call.get("function") or {}).get("name"), "arguments": call.get("arguments")}
            for call in calls
        ]
        batch = [{"role": "assistant", "tool_calls": replayed}]
        held = estimate_messages_tokens_conservative(results, dense_ascii = True)
        spent = (
            estimate_messages_tokens_conservative(rest)
            + estimate_messages_tokens_conservative(tools or [])
            + held
            + estimate_messages_tokens_conservative(batch, dense_ascii = True)
        )
    # Uncounted results get two characters a budget token: fit the window even at one token each.
    room = min(
        tool_result_budget(window, max_tokens, spent),
        tool_result_budget(window, _reply_floor(window), spent + held) // 2,
    )
    return room // (len(calls) - call_index)


def _split_top_level_json_objects(text: str) -> tuple[list[str], str]:
    """Top-level JSON objects plus any unfinished one; non-object text comes back whole. Must agree with splitTopLevelJsonObjects in chat/tool-call-arguments.ts."""
    unsplit: tuple[list[str], str] = ([], text)
    complete: list[str] = []
    depth = 0
    start = -1
    in_string = False
    escaped = False

    for i, ch in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if depth == 0:
            if ch == "{":
                depth = 1
                start = i
                continue
            if ch in " \t\n\r":
                continue
            return unsplit
        if ch == '"':
            in_string = True
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                segment = text[start : i + 1]
                try:
                    json.loads(
                        segment,
                        parse_constant = _reject_json_constant,
                        # As text: JSON.parse has no 4300-digit int cap.
                        parse_int = str,
                    )
                except (ValueError, TypeError):
                    return unsplit
                except RecursionError:
                    return unsplit
                complete.append(segment)
                start = -1

    return complete, ("" if start == -1 else text[start:])


@dataclass
class _BoundaryScan:
    """``_split_top_level_json_objects`` over a string that only ever grows. Rescanning per fragment
    is O(N^2); resuming is one pass. ``feed`` takes the same string extended, never a rewritten
    one, so ``_Turn`` drops the scan for any key a fork rewrites."""

    depth: int = 0
    start: int = -1
    in_string: bool = False
    escaped: bool = False
    scanned: int = 0
    complete: list[str] = field(default_factory = list)
    # Once unsplittable, appending can never make it splittable again.
    unsplittable: bool = False

    def feed(self, text: str) -> tuple[list[str], str]:
        if self.unsplittable:
            return [], text
        i = self.scanned
        while i < len(text):
            ch = text[i]
            if self.in_string:
                if self.escaped:
                    self.escaped = False
                elif ch == "\\":
                    self.escaped = True
                elif ch == '"':
                    self.in_string = False
                i += 1
                continue
            if self.depth == 0:
                if ch == "{":
                    self.depth = 1
                    self.start = i
                    i += 1
                    continue
                if ch in " \t\n\r":
                    i += 1
                    continue
                self.unsplittable = True
                return [], text
            if ch == '"':
                self.in_string = True
            elif ch == "{":
                self.depth += 1
            elif ch == "}":
                self.depth -= 1
                if self.depth == 0:
                    segment = text[self.start : i + 1]
                    try:
                        json.loads(
                            segment,
                            parse_constant = _reject_json_constant,
                            parse_int = str,
                        )
                    except (ValueError, TypeError, RecursionError):
                        self.unsplittable = True
                        return [], text
                    self.complete.append(segment)
                    self.start = -1
            i += 1
        self.scanned = len(text)
        return list(self.complete), ("" if self.start == -1 else text[self.start :])


@dataclass
class _Turn:
    """Accumulated state for one provider turn."""

    by_index: dict[Any, dict[str, Any]] = field(default_factory = dict)
    order: list[Any] = field(default_factory = list)
    # delta index -> call key: index, then (index, call_id) after a fork, or (index, "_split", n).
    open_key_by_index: dict[int, Any] = field(default_factory = dict)
    last_index: int | None = None
    split_seq: int = 0
    seq_by_key: dict[Any, int] = field(default_factory = dict)
    seq_counter: int = 0
    # Which call each id names: a fragment repeating one returns to its call.
    key_by_call_id: dict[str, Any] = field(default_factory = dict)
    # Resumable boundary scan per call, keyed the same as ``by_index``.
    scan_by_key: dict[Any, _BoundaryScan] = field(default_factory = dict)
    # Reported only once closed, so a stream cut after '{"a":1}{' cannot run half an argument.
    open_tail_keys: set[Any] = field(default_factory = set)
    # A repeated name is a resend or the next call; only the following object tells them apart.
    pending_extra: dict[Any, dict[str, Any]] = field(default_factory = dict)
    round: int = 0
    healed: list[dict[str, Any]] = field(default_factory = list)
    text: list[str] = field(default_factory = list)
    reasoning: list[str] = field(default_factory = list)
    # Kept even when not replayed: a turn that only thought is nudged.
    thought: list[str] = field(default_factory = list)
    reasoning_extra: dict[str, Any] | None = None
    finish_reason: str | None = None
    # Provider-run tool results keyed by call id, so a repeated end event cannot record one twice.
    hosted_results: dict[str, dict[str, Any]] = field(default_factory = dict)
    provider_compaction: dict[str, Any] | None = None
    usage: dict[str, Any] | None = None

    def note_reasoning_extra(self, extra: Any) -> None:
        """Accumulate Gemini's per-part replay envelopes across one provider turn."""
        if not isinstance(extra, dict):
            return
        previous = self.reasoning_extra if isinstance(self.reasoning_extra, dict) else {}
        merged = {**previous, **extra}
        previous_google = previous.get("google")
        incoming_google = extra.get("google")
        if isinstance(previous_google, dict) or isinstance(incoming_google, dict):
            old_google = previous_google if isinstance(previous_google, dict) else {}
            new_google = incoming_google if isinstance(incoming_google, dict) else {}
            google = {**old_google, **new_google}
            for singular, plural in (
                ("thought_part", "thought_parts"),
                ("answer_part", "answer_parts"),
            ):
                accumulated: list[dict[str, Any]] = []
                for source in (old_google, new_google):
                    many = source.get(plural)
                    if isinstance(many, list):
                        accumulated.extend(dict(part) for part in many if isinstance(part, dict))
                    one = source.get(singular)
                    if isinstance(one, dict):
                        accumulated.append(dict(one))
                if accumulated:
                    compacted: list[dict[str, Any]] = []
                    for part in accumulated:
                        signature = part.get("thought_signature") or part.get("thoughtSignature")
                        if (
                            compacted
                            and not signature
                            and not (
                                compacted[-1].get("thought_signature")
                                or compacted[-1].get("thoughtSignature")
                            )
                            and isinstance(part.get("text"), str)
                            and isinstance(compacted[-1].get("text"), str)
                        ):
                            compacted[-1]["text"] += part["text"]
                        else:
                            compacted.append(part)
                    google[plural] = compacted
                google.pop(singular, None)
            if google.get("thought_parts") or google.get("answer_parts"):
                # Native parts pin signatures; a legacy scalar would move one to unsigned text.
                google.pop("thought_signature", None)
                google.pop("thoughtSignature", None)
                google.pop("thought", None)
            merged["google"] = google
        self.reasoning_extra = merged

    def compaction_replay_message(self) -> dict[str, Any] | None:
        """Build one replay turn and remove Anthropic's native block from later metadata."""
        replay = self.provider_compaction
        extra = self.reasoning_extra
        if replay is None or not isinstance(extra, dict):
            return None if replay is None else {"role": "assistant", "content": [replay]}
        anthropic = extra.get("anthropic")
        native_content = anthropic.get("content") if isinstance(anthropic, dict) else None
        if not isinstance(native_content, list):
            return {"role": "assistant", "content": [replay]}
        native_compactions = [
            block
            for block in native_content
            if isinstance(block, dict) and block.get("type") == "compaction"
        ]
        if not native_compactions:
            return {"role": "assistant", "content": [replay]}
        self.reasoning_extra = {
            **extra,
            "anthropic": {
                **anthropic,
                "content": [
                    block
                    for block in native_content
                    if not (isinstance(block, dict) and block.get("type") == "compaction")
                ],
            },
        }
        return {
            "role": "assistant",
            "content": "",
            "extra_content": {
                "anthropic": {
                    **anthropic,
                    "content": [dict(native_compactions[-1])],
                }
            },
        }

    def note_hosted_tool_event(self, event: Any) -> None:
        """Keeps provider calls for replay; tool_end has no name or code, only tool_start does."""
        if not isinstance(event, dict):
            return
        kind = event.get("type")
        if kind == "compaction_block":
            encrypted = event.get("encrypted_content")
            content = event.get("content")
            if isinstance(encrypted, str) and encrypted:
                self.provider_compaction = {
                    "type": "compaction",
                    "encrypted_content": encrypted,
                }
            elif isinstance(content, str) and content:
                self.provider_compaction = {"type": "compaction", "content": content}
            return
        call_id = event.get("tool_call_id")
        if not isinstance(call_id, str) or not call_id:
            return
        if kind not in ("tool_start", "tool_end"):
            return

        entry = self.hosted_results.setdefault(call_id, {})
        name = event.get("tool_name")
        if isinstance(name, str) and name:
            entry["name"] = name
        # OpenAI names an image generation's prompt only on the end event, so merge both halves.
        arguments = _hosted_arguments_for_model(event.get("arguments"))
        if arguments:
            merged = dict(entry.get("arguments_obj") or {})
            merged.update(arguments)
            entry["arguments_obj"] = merged
            # Truncate with a notice: Anthropic passes the whole tool input, and a silent cut misleads.
            entry["arguments"] = _truncate_for_model(
                json.dumps(merged, separators = (",", ":")),
                _HOSTED_ARGUMENT_MAX_CHARS,
                joiner = " ",
            )

        if kind == "tool_start":
            return
        result = event.get("result")
        if isinstance(result, str):
            # Gemini reports code that printed nothing as ""; track ended separately from result.
            entry["ended"] = True
        if isinstance(result, str) and result.strip():
            if _carries_image_sentinel(result):
                # A Gemini plot with no stdout is only the sentinel, so stripping leaves an empty-looking result.
                entry["produced_image"] = True
            # Strip data URIs as for local results; only sandbox tools emit __FILES__.
            stripped = strip_result_for_model(result, entry.get("name"))
            if stripped.strip():
                entry["result"] = _truncate_for_model(stripped)
        if event.get("image_b64"):
            # image_generation sends an empty result and the picture separately; record that, not the bytes.
            entry["produced_image"] = True

    def hosted_replay_text(self) -> str:
        """The provider-run calls of this turn, as prose for the next request."""
        blocks: list[str] = []
        for entry in self.hosted_results.values():
            result = entry.get("result", "")
            produced_image = entry.get("produced_image")
            if not result and not produced_image and not entry.get("ended"):
                continue
            name = entry.get("name") or "tool"
            header = f"[{name} result]"
            arguments = entry.get("arguments")
            if arguments:
                header = f"[{name} {arguments}]"
            # Empty calls still appear as "(no output)", so the model can tell a run from one never run.
            body = result or ("(produced an image)" if produced_image else "(no output)")
            if result and produced_image:
                body = f"{result}\n(produced an image)"
            blocks.append(f"{header}\n{body}")
        return "\n\n".join(blocks)

    def merge_structured(self, raw_calls: list[Any]) -> None:
        for raw_call in raw_calls:
            if not isinstance(raw_call, dict):
                continue
            index = raw_call.get("index")
            if not isinstance(index, int) or isinstance(index, bool):
                # Some servers stamp index only on the first fragment; continue the open call.
                index = self.last_index if self.last_index is not None else len(self.order)
            call_id = raw_call.get("id")
            # index restarts at 0 every tool round, so bare fragments belong to the newest call.
            key: Any = self.open_key_by_index.get(index, index)
            if isinstance(call_id, str) and call_id:
                # A known call id beats the latest-index mapping, so a repeated-id fragment returns to its own call.
                owner = self.key_by_call_id.get(call_id)
                if owner is not None:
                    key = owner
                elif self.by_index.get(key, {}).get("id"):
                    # Two calls at one index: key the second on its id rather than merge their JSON.
                    key = (index, call_id)
            # A closed object takes no more content, so the next arguments belong to the next call.
            held = self.by_index.get(key)
            new_function = raw_call.get("function")
            new_arguments = _argument_fragment(
                new_function.get("arguments") if isinstance(new_function, dict) else None
            )
            new_name = new_function.get("name") if isinstance(new_function, dict) else None
            # Only a fragment starting with "{" opens a next call; an id naming a different call does too.
            held_name_now = held["function"]["name"] if held is not None else ""
            id_names_another_call = bool(
                isinstance(call_id, str)
                and call_id
                and isinstance(new_name, str)
                and new_name
                and held_name_now
                # Not a prefix test: "web" and "web_search" can both exist.
                and new_name != held_name_now
            )
            # Snapshot providers repeat finished calls verbatim: skip exact repeats only, so a second call opens.
            resends_this_call = bool(
                held is not None
                and isinstance(call_id, str)
                and call_id
                and not held.get("id")
                and isinstance(new_name, str)
                and new_name == held_name_now
                and isinstance(new_arguments, str)
                and new_arguments == held["function"]["arguments"]
            )
            # A name at a closed slot starts a call; a shared prefix proves nothing ("web" vs "web_search").
            names_next_call = bool(
                isinstance(new_name, str)
                and new_name
                and held_name_now
                # llama-server and vLLM resend the same name; forking would run the call twice.
                and new_name != held_name_now
            )
            opens_next_call = (
                bool(isinstance(new_arguments, str) and new_arguments.strip().startswith("{"))
                or id_names_another_call
                or names_next_call
            ) and not resends_this_call
            # Announcements lack an object; another name with one is the next call, not glue.
            announces_over_announcement = (
                held is not None
                and (held.get("announced_only") is True or held.get("resend_suspect") is True)
                and not held["function"]["arguments"]
                and isinstance(new_name, str)
                and bool(new_name)
                and new_name != held_name_now
                and isinstance(new_arguments, str)
                and new_arguments.strip().startswith("{")
            )
            # Repeated id continues the slot even when arguments look complete, or two calls share one id.
            names_this_call = (
                held is not None
                and isinstance(call_id, str)
                and bool(call_id)
                and held.get("id") == call_id
            )
            slot_is_closed = False
            if held is not None and not names_this_call:
                closed, unfinished = self._scan(key, held["function"]["arguments"])
                slot_is_closed = bool(closed) and not unfinished
            extra = raw_call.get("extra_content")
            # Metadata on a repeated name belongs to whichever call the next object opens.
            extra_is_ambiguous = bool(
                slot_is_closed
                and isinstance(new_name, str)
                and new_name
                and new_name == held_name_now
                and isinstance(extra, dict)
                and extra
            )
            if (slot_is_closed and opens_next_call) or announces_over_announcement:
                if announces_over_announcement and held is not None:
                    # Taken over while it held only its name.
                    held["superseded"] = True
                self.split_seq += 1
                waiting = self.pending_extra.pop(key, None)
                key = (index, "_split", self.split_seq)
                if waiting:
                    # The object proved the repeated name announced this call.
                    extra = {**waiting, **extra} if isinstance(extra, dict) else waiting
            self.last_index = index
            self.open_key_by_index[index] = key
            if key not in self.by_index:
                # Nameless second calls inherit the held name, since nameless deltas are otherwise dropped.
                opening_name = new_name if isinstance(new_name, str) and new_name else held_name_now
                self.by_index[key] = {
                    "id": "",
                    "type": "function",
                    "function": {"name": opening_name, "arguments": ""},
                    # A name with no arguments field is an announcement; a zero-parameter tool sends empty string arguments instead.
                    "announced_only": new_arguments is None and bool(opening_name),
                    # Only the provider's own announcement runs unfilled, not a fork's guess or a slot it opened itself.
                    "from_fork": held is not None,
                    # A name extending the fork's leftover name is likely a resend: it opens a slot rather than gluing.
                    "resend_suspect": bool(
                        opening_name
                        and held_name_now
                        and opening_name != held_name_now
                        and opening_name.startswith(held_name_now)
                    ),
                }
                self.seq_by_key[key] = self._next_seq()
                # First-seen order: provider indexes can be negative or out of order.
                self.order.append(key)
            current = self.by_index[key]
            if new_arguments is not None:
                current["announced_only"] = False
            if isinstance(call_id, str) and call_id:
                current["id"] = call_id
                self.key_by_call_id.setdefault(call_id, key)
            # So a fork below can hand this delta's metadata to its own call.
            extra_before = current.get("extra_content")
            if extra_is_ambiguous:
                self.pending_extra[key] = {
                    **self.pending_extra.get(key, {}),
                    **extra,
                }
            elif isinstance(extra, dict) and extra:
                # Gemini 3 thoughtSignature is per call; the native translator rejects a replay without it.
                current["extra_content"] = {**current.get("extra_content", {}), **extra}
            function = raw_call.get("function")
            if isinstance(function, dict):
                # llama-server resends names; OpenAI fragments: prefix replaces, else appends.
                fragment = function.get("name")
                name_before = current["function"]["name"]
                # Never rename a closed object that has a name: one tool's arguments would land under another's name.
                if isinstance(fragment, str) and fragment and not (slot_is_closed and name_before):
                    if fragment.startswith(name_before):
                        current["function"]["name"] = fragment
                    else:
                        current["function"]["name"] = name_before + fragment
                if isinstance(new_arguments, str) and not resends_this_call:
                    current["function"]["arguments"] += new_arguments
                    if not (isinstance(call_id, str) and call_id):
                        # Id-less streams have no ids to fork on, so split glued argument objects.
                        self._fork_glued_arguments(
                            index,
                            key,
                            current,
                            name_before,
                            fragment if isinstance(fragment, str) else "",
                            extra_before,
                            extra if isinstance(extra, dict) and extra else None,
                        )

    def _scan(self, key: Any, text: str) -> tuple[list[str], str]:
        """Resumes the scan for key: same result as a full rescan, costing only new bytes."""
        scan = self.scan_by_key.get(key)
        if scan is None:
            scan = _BoundaryScan()
            self.scan_by_key[key] = scan
        return scan.feed(text)

    def _fork_glued_arguments(
        self,
        index: int,
        key: Any,
        current: dict[str, Any],
        name_before: str,
        incoming_name: str,
        extra_before: dict[str, Any] | None,
        incoming_extra: dict[str, Any] | None,
    ) -> None:
        complete, tail = self._scan(key, current["function"]["arguments"])
        segments = complete + ([tail] if tail else [])
        if len(segments) < 2:
            return
        # Rewriting this slot's arguments (not extending them) invalidates the resumable scan, so drop it.
        self.scan_by_key.pop(key, None)
        # Per-call metadata stays with one call: two calls sharing a thoughtSignature is rejected.
        current["function"]["arguments"] = segments[0]
        # The slot keeps its own name: merging a delta's name gave "alphagamma", matching no tool.
        born_name = incoming_name or name_before
        current["function"]["name"] = name_before or born_name
        # Metadata belongs to the last call: Gemini checks the signature against the call it rides.
        if incoming_extra is not None:
            if extra_before:
                current["extra_content"] = extra_before
            else:
                current.pop("extra_content", None)
        open_key: Any = key
        for segment in segments[1:]:
            self.split_seq += 1
            born_key = (index, "_split", self.split_seq)
            self.by_index[born_key] = {
                "id": "",
                "type": "function",
                "function": {"name": born_name, "arguments": segment},
            }
            self.seq_by_key[born_key] = self._next_seq()
            if tail and segment is segments[-1]:
                self.open_tail_keys.add(born_key)
            self.order.append(born_key)
            open_key = born_key
        if incoming_extra is not None:
            self.by_index[open_key]["extra_content"] = dict(incoming_extra)
        # Later id-less fragments continue the last call.
        self.open_key_by_index[index] = open_key

    def _call_is_finished(self, key: Any) -> bool:
        """A stray trailing brace looks complete; dropping an unfinished call beats running it."""
        if key not in self.open_tail_keys:
            return True
        closed, unfinished = _split_top_level_json_objects(
            self.by_index[key]["function"]["arguments"]
        )
        return bool(closed) and not unfinished

    def _next_seq(self) -> int:
        self.seq_counter += 1
        return self.seq_counter

    def calls(
        self,
        taken: set[str] | None = None,
        cards: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Ids stay unique across turns: taken holds earlier ids so restarts cannot collide; cards holds the card ids the client keeps for the whole response"""
        seen: set[str] = taken if taken is not None else set()
        painted: set[str] = cards if cards is not None else set()
        out: list[dict[str, Any]] = []
        # Sort on the sequence number alone so announcement order holds, since an index opening in between cannot reorder calls; comparing calls raises.
        numbered = [
            (
                self.seq_by_key.get(key, position),
                key[0] if isinstance(key, tuple) else key,
                self.by_index[key],
            )
            for position, key in enumerate(self.order)
            if self._call_is_finished(key)
        ]
        ordered = [
            (index, call) for _, index, call in sorted(numbered, key = lambda triple: triple[0])
        ]
        # Superseded announcements and false resends are not calls; their Gemini signature goes to the call they were taken for. A lone announcement is kept.
        for key, waiting in self.pending_extra.items():
            # No object ever came, so the repeated name was that call's after all and so is the metadata that rode it.
            held = self.by_index.get(key)
            if held is not None and waiting:
                held["extra_content"] = {**held.get("extra_content", {}), **waiting}
        self.pending_extra.clear()
        kept: list[tuple[Any, dict[str, Any]]] = []
        for index, call in ordered:
            never_ran = not call["function"]["arguments"]
            if never_ran and (
                call.get("superseded") is True
                or call.get("resend_suspect") is True
                or (call.get("announced_only") is True and call.get("from_fork") is True)
            ):
                extra = call.get("extra_content")
                if isinstance(extra, dict) and extra and kept:
                    previous = kept[-1][1]
                    previous["extra_content"] = {**previous.get("extra_content", {}), **extra}
                continue
            kept.append((index, call))
        ordered = kept
        # Reserve provider ids first so minted card ids never collide; reserve only calls _normalized_call keeps, or released ids put the client out of step.
        painted.update(
            call["id"]
            for _, call in ordered
            if isinstance(call.get("id"), str) and call["id"] and _normalized_call(call) is not None
        )
        for position, (index, call) in enumerate(ordered + [(None, call) for call in self.healed]):
            streamed_id = call.get("id")
            normalized = _normalized_call(call, fallback_id = f"call_{self.round}_{position}")
            if normalized is None:
                continue
            if not (isinstance(streamed_id, str) and streamed_id):
                # No id on the wire: mint the client's card id for card events; the conversation id stays untouched.
                card_id = _mint_streamed_card_id(painted, index)
                painted.add(card_id)
                normalized["card_id"] = card_id
            if normalized["id"] in seen:
                # Card events keep the streamed id the client painted with; the renamed id is what replays.
                normalized["stream_id"] = normalized["id"]
                # The renamed id is replayed too, so keep counting up until unique.
                renamed = f"{normalized['id']}_{self.round}_{position}"
                attempt = 0
                while renamed in seen:
                    attempt += 1
                    renamed = f"{normalized['id']}_{self.round}_{position}_{attempt}"
                normalized["id"] = renamed
            seen.add(normalized["id"])
            out.append(normalized)
        return out


def _rewrite_content(payload: dict[str, Any], choice: dict[str, Any], text: str) -> str:
    new_delta = {key: value for key, value in choice.get("delta", {}).items() if key != "content"}
    if text:
        new_delta["content"] = text
    new_choice = {key: value for key, value in choice.items() if key != "delta"}
    new_choice["delta"] = new_delta
    new_payload = {key: value for key, value in payload.items() if key != "choices"}
    new_payload["choices"] = [new_choice] + list(payload.get("choices", [])[1:])
    return _sse(new_payload)


def _split_turn_end(
    payload: dict[str, Any], choice: dict[str, Any], delta: dict[str, Any]
) -> tuple[str | None, str]:
    """Only finish_reason waits for the healer; content is sent now so residue cannot reorder text."""
    now_choice = {key: value for key, value in choice.items() if key != "finish_reason"}
    now_choice["delta"] = delta
    now_payload = {key: value for key, value in payload.items() if key != "choices"}
    now_payload["choices"] = [now_choice] + list(payload.get("choices", [])[1:])
    now = _sse(now_payload) if (delta or len(now_payload["choices"]) > 1) else None

    held_payload = {key: value for key, value in payload.items() if key != "choices"}
    held_payload["choices"] = [
        {
            "index": choice.get("index", 0),
            "delta": {},
            "finish_reason": choice.get("finish_reason"),
        }
    ]
    return now, _sse(held_payload)


def _unrun_provenance(tool_name: str, round_id: int) -> dict[str, Any]:
    """MCP display names keep unrun calls from showing the internal server id or an alias."""
    provenance: dict[str, Any] = {"source": "local", "round_id": round_id}
    mcp = mcp_display_parts(tool_name)
    if mcp:
        provenance["mcp_server"] = mcp[0]
        provenance["mcp_tool"] = mcp[1]
    return provenance


def _unrun_call_card(
    *, tool_name: str, tool_call_id: str, arguments: Any, result: str, provenance: dict[str, Any]
) -> list[str]:
    """A lone tool_end would name a card that was never opened, so the loop opens one before closing it."""
    shown = arguments if isinstance(arguments, dict) else {}
    return [
        _sse(
            {
                "type": "tool_start",
                "tool_name": tool_name,
                "tool_call_id": tool_call_id,
                "arguments": shown,
                "arguments_text": canonical_arguments_text(shown),
                "provenance": provenance,
            }
        ),
        _sse(
            {
                "type": "tool_end",
                "tool_name": tool_name,
                "tool_call_id": tool_call_id,
                "result": result,
                "provenance": provenance,
            }
        ),
    ]


def _is_strict_prefix_of_declared(name: str, declared_names: set[str]) -> bool:
    return any(other != name and other.startswith(name) for other in declared_names)


def _mcp_provenance_by_id(
    turn: "_Turn", declared_names: set[str], stamped: set[str]
) -> dict[str, Any]:
    """Stamps each call id once its name is a declared tool; a strict-prefix name waits for tool_start."""
    stamps: dict[str, Any] = {}
    for call in turn.by_index.values():
        call_id = call.get("id")
        if not isinstance(call_id, str) or not call_id or call_id in stamped:
            continue
        function = call.get("function")
        name = function.get("name") if isinstance(function, dict) else None
        if not isinstance(name, str) or name not in declared_names:
            continue
        if _is_strict_prefix_of_declared(name, declared_names):
            continue
        # Mark before the lookup: mcp_display_parts hits SQLite and is falsy without a display_name.
        stamped.add(call_id)
        if not mcp_display_parts(name):
            continue
        stamps[call_id] = provisional_tool_provenance(name)
    return stamps


def _status_sse(text: str) -> str:
    """Tool badge text, in the shape the chat client already parses."""
    return _sse({"type": "tool_status", "content": text})


def _merge_usage(totals: dict[str, Any], usage: Any) -> None:
    """Sums detail sub-objects too, so a multi-turn total does not understate cost or cache hits."""
    if not isinstance(usage, dict):
        return
    for field, value in usage.items():
        if isinstance(value, bool) or field == "context_tokens":
            continue
        if isinstance(value, int):
            totals[field] = totals.get(field, 0) + value
            continue
        if field not in _USAGE_DETAIL_FIELDS or not isinstance(value, dict):
            continue
        bucket = totals.setdefault(field, {})
        if not isinstance(bucket, dict):
            continue
        for detail, count in value.items():
            if isinstance(count, int) and not isinstance(count, bool):
                bucket[detail] = bucket.get(detail, 0) + count


def _update_usage_snapshot(snapshot: dict[str, Any], usage: dict[str, Any]) -> None:
    for field, value in usage.items():
        if isinstance(value, bool):
            continue
        if isinstance(value, int):
            snapshot[field] = value
        elif field in _USAGE_DETAIL_FIELDS and isinstance(value, dict):
            bucket = snapshot.setdefault(field, {})
            if not isinstance(bucket, dict):
                continue
            for detail, count in value.items():
                if isinstance(count, int) and not isinstance(count, bool):
                    bucket[detail] = count


def _usage_int(usage: dict[str, Any], field: str) -> int:
    value = usage.get(field)
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def _pass_context_tokens(usage: dict[str, Any]) -> int:
    own = _usage_int(usage, "context_tokens")
    if own > 0:
        return own
    parts = _usage_int(usage, "prompt_tokens") + _usage_int(usage, "completion_tokens")
    return max(parts, _usage_int(usage, "total_tokens"))


def _usage_chunk_line(
    model: str, totals: dict[str, Any], timings: dict[str, Any] | None
) -> str | None:
    if not totals:
        return None
    chunk: dict[str, Any] = {
        "id": "chatcmpl-external-tools",
        "object": "chat.completion.chunk",
        "model": model,
        "choices": [],
        "usage": totals,
    }
    if timings is not None:
        # Report the last turn's timings; speeds cannot be summed.
        chunk["timings"] = timings
    return _sse(chunk)


def _is_usage_only(payload: dict[str, Any]) -> bool:
    choices = payload.get("choices")
    return "usage" in payload and isinstance(choices, list) and not choices


def _replayed_call_ids(conversation: list[dict[str, Any]]) -> set[str]:
    """Healer ids restart each request, so replayed ids are seeded to make calls() rename a collision."""
    taken: set[str] = set()
    for message in conversation:
        if not isinstance(message, dict):
            continue
        for call in message.get("tool_calls") or []:
            if isinstance(call, dict) and isinstance(call.get("id"), str) and call["id"]:
                taken.add(call["id"])
        result_id = message.get("tool_call_id")
        if isinstance(result_id, str) and result_id:
            taken.add(result_id)
    return taken


def _openai_compaction_item(event: Any) -> str | None:
    if not isinstance(event, dict) or event.get("type") != "compaction_block":
        return None
    encrypted = event.get("encrypted_content")
    return encrypted if isinstance(encrypted, str) and encrypted else None


def _with_openai_compaction(
    conversation: list[dict[str, Any]], compaction: tuple[list[dict[str, Any]], str] | None
) -> list[dict[str, Any]]:
    """OpenAI compaction item goes after the messages it covers, else the provider re-compacts."""
    if compaction is None:
        return conversation
    sent, encrypted = compaction
    # A continuation merges into the last message sent rather than appending, and that message is no longer covered.
    covered = next(
        (index for index, message in enumerate(sent) if conversation[index] is not message),
        len(sent),
    )
    carrier = {
        "role": "assistant",
        "content": "",
        "extra_content": {"openai_responses_compaction": encrypted},
    }
    return [*conversation[:covered], carrier, *conversation[covered:]]


def _append_user_turn(conversation: list[dict[str, Any]], content: str) -> None:
    """Merges into a trailing user turn: a turn whose calls were all no-ops adds no assistant message, and a strict server rejects two user turns in a row."""
    if not content:
        return
    last = conversation[-1] if conversation else None
    if isinstance(last, dict) and last.get("role") == "user":
        conversation[-1] = {
            **last,
            "content": with_appended_text(last.get("content") or "", f"\n\n{content}"),
        }
        return
    conversation.append({"role": "user", "content": content})


def _advance_tool_stream(generator: Any, outcome: dict[str, Any]) -> Any:
    try:
        return next(generator)
    except StopIteration as stop:
        outcome["result"] = stop.value
        return _STEP_DONE


def _web_fetch_host(tool_name: str, arguments: Any) -> str | None:
    if tool_name != "web_search" or not isinstance(arguments, dict):
        return None
    if UNPARSED_ARGUMENTS_KEY in arguments:
        return None
    url = arguments.get("url")
    if not isinstance(url, str) or not url.strip():
        return None
    try:
        host = urllib.parse.urlsplit(tools_module._normalize_url_scheme(url.strip())).hostname
    except ValueError:
        return None
    return host or None


class _StartedToolStream:
    """A URL read started before its turn; buffers its stream's events until the loop reads them."""

    def __init__(self, stream: Any, decision: Any, cancel_event: threading.Event) -> None:
        self.decision = decision
        self.host = _web_fetch_host(decision.tool_name, decision.arguments)
        self._stream = stream
        self._cancel_event = cancel_event
        self._events: queue.Queue = queue.Queue()
        self._stop = threading.Event()
        self._pumped = threading.Event()
        self._finished = False
        # Same account context as a step thread.
        context = contextvars.copy_context()
        self._thread = threading.Thread(
            target = context.run,
            args = (self._pump,),
            name = "tool-prefetch",
            daemon = True,
        )
        self._thread.start()

    def _pump(self) -> None:
        try:
            while not self._stop.is_set():
                try:
                    event = next(self._stream)
                except StopIteration as stop:
                    self._pumped.set()
                    self._events.put((True, stop.value))
                    return
                self._events.put((False, event))
            # Only after close(): the stream's early-close path joins its worker.
            self._stream.close()
            self._events.put((True, None))
        except BaseException as exc:  # noqa: BLE001 - re-raised to the reader in order
            self._pumped.set()
            self._events.put((None, exc))

    def __iter__(self) -> "_StartedToolStream":
        return self

    def __next__(self) -> Any:
        if self._finished:
            raise StopIteration
        done, value = self._events.get()
        if done is False:
            return value
        self._finished = True
        if done is None:
            raise value
        raise StopIteration(value)

    def serves(self, decision: Any) -> bool:
        started = self.decision
        return (
            decision.tool_name == started.tool_name
            and decision.arguments == started.arguments
            and decision.key == started.key
            and decision.card_id == started.card_id
        )

    def wait(self) -> None:
        self._thread.join()

    def close(self) -> None:
        """Cancels the tool, as closing the generator mid-run does."""
        if self._finished or self._pumped.is_set():
            return
        if self._thread.is_alive():
            self._cancel_event.set()
            self._stop.set()
            self._thread.join(timeout = 5.0)


async def _settle_started_stream(
    started: _StartedToolStream, cancel_event: threading.Event
) -> None:
    """An unused started read: stopped on cancel, else awaited, since stopping it cancels the turn."""
    if cancel_event.is_set():
        started.close()
        return
    await asyncio.to_thread(started.wait)


async def _drain_step_task(task: Any, cancel_event: threading.Event) -> None:
    """Closing a generator mid-next() raises and skips its cleanup, so the worker thread is joined first."""
    if task is None:
        return
    if task.done():
        try:
            task.exception()
        except (asyncio.CancelledError, Exception):
            pass
        return
    cancel_event.set()
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            cancel_event.set()
            continue
        except Exception:
            break
    try:
        task.exception()
    except (asyncio.CancelledError, Exception):
        pass


async def stream_with_studio_tools(
    transport: ToolLoopTransport,
    *,
    run: ToolLoopRun,
    policy: ToolLoopPolicy,
    cancel_event: threading.Event,
    mcp_image = None,
) -> AsyncIterator[str]:
    # A stream closed or failing mid-batch stops reads started ahead of their turn.
    started_fetches: dict[int, _StartedToolStream] = {}
    inner = _stream_with_studio_tools(
        transport,
        run = run,
        policy = policy,
        cancel_event = cancel_event,
        mcp_image = mcp_image,
        started_fetches = started_fetches,
    )
    try:
        async for line in inner:
            yield line
    finally:
        try:
            await inner.aclose()
        finally:
            for started in list(started_fetches.values()):
                started.close()
            started_fetches.clear()


async def _stream_with_studio_tools(
    transport: ToolLoopTransport,
    *,
    run: ToolLoopRun,
    policy: ToolLoopPolicy,
    cancel_event: threading.Event,
    mcp_image,
    started_fetches: "dict[int, _StartedToolStream]",
) -> AsyncIterator[str]:
    # Off the loop: restoring may parse an envelope.
    restored = await asyncio.to_thread(restore_replayed_tool_results, run.messages)
    conversation = [dict(message) for message in restored]
    if mcp_image is not None:
        targets = await asyncio.to_thread(mcp_image_targets, sorted(_tool_names(policy.tools)))
        conversation = note_attached_image(conversation, targets)
    openai_compaction: tuple[list[dict[str, Any]], str] | None = None
    resumes_partial = run.continue_final_message
    # cap run-owned image parts across the full loop without counting caller attachments.
    loop_mcp_image_parts: list = list(run.promoted_image_parts)
    # search_conversation filters on this: the request plus every message the loop added, so a
    # result of this turn that a refit evicted stays findable (llama_cpp's _extend_live_branch).
    live_branch = list(restored)
    live_branch_ids = {id(message) for message in conversation}

    def extend_live_branch() -> list[dict]:
        for message in conversation:
            if id(message) not in live_branch_ids:
                live_branch_ids.add(id(message))
                live_branch.append(message)
        return list(live_branch)

    remaining = policy.max_calls
    unlimited = remaining >= 9999
    session_id = run.session_id
    thread_id = run.thread_id
    tools = policy.tools
    tool_choice = run.tool_choice if run.tool_choice is not None else "auto"
    allowed_tool_names = _tool_names(tools)
    tool_call_timeout = policy.timeout
    from state.tool_policy import (
        account_tool_stream,
        needs_tool_confirmation,
        normalize_sandbox_level,
        normalize_tool_permissions,
        requires_os_isolation,
        runs_without_os_sandbox,
    )

    permission_mode, bypass_permissions = normalize_tool_permissions(
        policy.permission_mode, policy.bypass_permissions
    )
    from state.tool_approvals import LiveToolPermissions, bind_permission_upgrade

    live_permissions = policy.shared_live_permissions or LiveToolPermissions(
        session_id, cancel_event
    )
    scoped_tool_stream = account_tool_stream(stream_tool_execution)
    confirm_tool_calls = policy.confirm_calls
    rag_scope = policy.rag_scope
    website_policy = policy.website_policy
    sandbox_level = normalize_sandbox_level(policy.sandbox_level)

    from core.inference.skill_mentions import load_mentioned_skills

    skill_loads = load_mentioned_skills(
        conversation,
        # "none" / a zero budget withdraw read_skill, so they withdraw the preload too.
        tools if tool_choice != "none" and (unlimited or remaining > 0) else [],
        permission_mode = permission_mode,
        bypass_permissions = bypass_permissions,
        confirm_tool_calls = confirm_tool_calls,
        session_id = session_id,
        cancel_event = cancel_event,
        permission_upgrade = live_permissions,
        continue_final_message = run.continue_final_message,
    )
    load_task = None
    flush_approval = False
    try:
        while True:
            load_task = asyncio.ensure_future(asyncio.to_thread(next, skill_loads, _STEP_DONE))
            # Same handshake as a gated tool card: early separate keepalive, then heartbeats while Ask waits.
            timeout = _TOOL_APPROVAL_FLUSH_DELAY_S if flush_approval else TOOL_HEARTBEAT_INTERVAL_S
            done, _pending = await asyncio.wait({load_task}, timeout = timeout)
            while not done:
                yield _SSE_KEEPALIVE
                done, _pending = await asyncio.wait({load_task}, timeout = TOOL_HEARTBEAT_INTERVAL_S)
            event = load_task.result()
            load_task = None
            if event is _STEP_DONE:
                break
            flush_approval = event.get("status") == "awaiting_approval"
            yield _sse(event)
    finally:
        await _drain_step_task(load_task, cancel_event)
        skill_loads.close()
    # Allowlist is the selected catalog, never None: unrestricted parse re-opens markerless promotion.
    heal_names = (
        heal_gate(policy.auto_heal, tools, tool_choice) if transport.heals_text_tool_calls else None
    )
    transport_sanitizes = bool(getattr(transport, "sanitizes_provider_frames", False))

    skip_autoinject = run.continue_final_message or (
        confirm_tool_calls and not bypass_permissions and permission_mode not in ("auto", "off")
    )
    autoinject = (
        None
        if skip_autoinject
        else await asyncio.to_thread(build_rag_autoinject, conversation, rag_scope)
    )
    if autoinject:
        for event in autoinject["events"]:
            yield _sse(event)
        conversation.extend(autoinject["messages"])

    exchange = run.mcp_match_exchange
    if (
        exchange
        and exchange.get("messages")
        and tool_choice != "none"
        and not forced_tool_name(tool_choice)
        and not run.continue_final_message
        and (unlimited or remaining > 0)
        # A knowledge-base search already ends the prompt in a tool result.
        and (autoinject or not exchange.get("costs_thinking"))
    ):
        for event in exchange["events"]:
            yield _sse(event)
        conversation.extend(exchange["messages"])

    round_id = 0
    executed_any = False
    model_name = run.model or "external"
    usage_totals: dict[str, Any] = {}
    last_timings: dict[str, Any] | None = None
    # Same ledger as the local loops: repeated calls cannot spend budget; a terminal no-op still ends.
    controller = ToolLoopController(
        tools = tools,
        auto_heal_tool_calls = policy.auto_heal is not False,
        deduplicate_tool_calls = policy.deduplicate_tool_calls is not False,
        session_id = session_id,
        thread_id = thread_id,
        loaded_mcp_tools = run.loaded_mcp_tools,
    )
    if hasattr(transport, "before_send"):
        transport.before_send = controller.messages_to_send
    tool_hint = ", ".join(sorted(allowed_tool_names))
    reprompts = 0
    max_reprompts = MAX_ACT_REPROMPTS
    last_reprompt_text = ""
    thought_nudged = False
    provider_turns = 0
    used_call_ids: set[str] = _replayed_call_ids(conversation)
    # The client keeps one card list across rounds, so numbering carries over.
    painted_card_ids: set[str] = set()
    spent_budget_passes = 0
    fruitless_turns = 0
    # Headroom for no-op, nudge and final-answer passes; unlimited keeps its own budget, not a smaller cap, or productive runs get cut short.
    max_provider_turns = max(1, remaining) + 2 * MAX_ACT_REPROMPTS + 4
    provider_retries = 0

    while not cancel_event.is_set():
        if provider_turns >= max_provider_turns:
            # Caps requests for unrunnable tools (disabled or budget gone) so the conversation stays bounded.
            break
        if run.served_window is not None:
            # Every turn: a custom server is asked for usage only while its window is cached (60 s).
            await run.served_window()
        provider_turns += 1
        turn = _Turn(round = provider_turns)
        # Clear stale timings even if this turn sends no usage chunk.
        last_timings = None
        # Per turn: ids restart each turn, so a later call_0 is a new card.
        mcp_stamped_ids: set[str] = set()
        healer = None
        # Hold the turn-ending chunk until finalize() says whether a call was promoted, then arm the headerless stripper; arming at promotion is too late.
        held_final: str | None = None
        provider_error_line: str | None = None
        provider_error: Any = None

        # A model that searches again and finds nothing new is not using the found tools, so declare them.
        held = exchange is not None and not controller.release_mcp_listing
        controller.mcp_listing_held = held
        # Text healing still needs the schemas delivered in search results.
        active_tools = controller.active_tools(include_deferred = not held)
        decoding_tools = controller.active_tools(include_deferred = True) if held else active_tools
        if hasattr(transport, "grammar_tools"):
            transport.grammar_tools = decoding_tools if decoding_tools != active_tools else None
        loaded = (
            [t for t in decoding_tools if (t.get("function") or {}).get("name") not in heal_names]
            if heal_names
            else []
        )
        turn_heal_tools = tools + loaded if loaded else tools
        turn_heal_names = (
            heal_gate(policy.auto_heal, turn_heal_tools, tool_choice) if loaded else heal_names
        )
        tools_available = (
            tool_choice != "none" and bool(active_tools) and (unlimited or remaining > 0)
        )
        # Withdraw the catalog and pin "none" so the model cannot call a tool it was just denied.
        turn_tool_choice = tool_choice if tools_available else "none"
        # A forced tool_choice lasts until a call happens; the result follow-up must stay free for prose.
        if executed_any and turn_tool_choice not in ("auto", "none"):
            turn_tool_choice = "auto"

        sent_messages = list(conversation)
        generator = transport.stream(
            messages = _with_openai_compaction(conversation, openai_compaction),
            tools = active_tools if tools_available else None,
            tool_choice = turn_tool_choice,
            cancel_event = cancel_event,
        )
        try:
            async for line in generator:
                if _is_done_sentinel(line):
                    continue
                # Strip provider copies of our card vocabulary, or they paint cards for tools that never ran; skip if the transport did it, else billed hosted results drop.
                if not transport_sanitizes:
                    sanitized = sanitize_provider_sse_line(line)
                    if sanitized is None:
                        continue
                    line = sanitized
                payload = _chunk_payload(line)
                if payload is None:
                    yield line
                    continue
                # Routers name the concrete model on each chunk; prefer it for the summed usage chunk.
                upstream_model = payload.get("model")
                if isinstance(upstream_model, str) and upstream_model:
                    model_name = upstream_model
                if "usage" in payload and isinstance(payload.get("usage"), dict):
                    if turn.usage is None:
                        turn.usage = {}
                    _update_usage_snapshot(turn.usage, payload["usage"])
                # Strata sends timings on the finish chunk, not with usage.
                if isinstance(payload.get("timings"), dict):
                    last_timings = payload["timings"]
                error = payload.get("error")
                if is_sse_error(error):
                    # Choice and usage filtering can swallow a mixed error chunk.
                    if "choices" in payload or "usage" in payload:
                        line = _sse({"error": error})
                    if healer is not None:
                        for kind, value in healer.finalize(promote = False):
                            if kind == "text" and value:
                                turn.text.append(value)
                                yield _sse({"choices": [{"index": 0, "delta": {"content": value}}]})
                    provider_error_line = line
                    provider_error = error
                    break
                if "usage" in payload:
                    if _is_usage_only(payload):
                        # Usage is withheld and sent as one sum at loop end, so multi-turn answers avoid partial counts.
                        continue
                    # Preserve content, but emit usage and timings only in the final summary chunk.
                    payload.pop("usage", None)
                    payload.pop("timings", None)
                    line = "data: " + json.dumps(payload, separators = (",", ":"))
                choices = payload.get("choices")
                choice = choices[0] if isinstance(choices, list) and choices else {}
                if not isinstance(choice, dict):
                    yield line
                    continue
                if turn_heal_names and healer is None and choices:
                    healer = StreamToolCallHealer(
                        turn_heal_names,
                        turn_heal_tools,
                        native = getattr(transport, "native_tool_format", None),
                        skip_leading_think = True,
                        prefilled_thought_closers = getattr(
                            transport, "prefilled_thought_closers", ()
                        ),
                    )

                delta = choice.get("delta")
                delta = delta if isinstance(delta, dict) else {}
                # vLLM 0.11+ streams thinking as `reasoning`; llama-server and Kimi as `reasoning_content`.
                reasoning = delta.get("reasoning_content")
                if reasoning is None:
                    reasoning = delta.get("reasoning")
                if healer is not None and isinstance(reasoning, str):
                    healer.separate_reasoning_seen()
                if isinstance(reasoning, str):
                    turn.thought.append(reasoning)
                    if getattr(transport, "preserves_reasoning", False):
                        turn.reasoning.append(reasoning)
                content = delta.get("content")
                raw_calls = delta.get("tool_calls")
                extra = delta.get("extra_content")
                turn.note_reasoning_extra(extra)
                turn.note_hosted_tool_event(payload.get("_toolEvent"))
                compaction = _openai_compaction_item(payload.get("_toolEvent"))
                if compaction:
                    openai_compaction = (sent_messages, compaction)
                if isinstance(choice.get("finish_reason"), str):
                    turn.finish_reason = choice["finish_reason"]
                # Only a live healer can promote a call this turn; once dormant, the wire carries tool_calls.
                hold_final = (
                    isinstance(choice.get("finish_reason"), str)
                    and healer is not None
                    and not healer.dormant
                )

                if isinstance(raw_calls, list) and raw_calls:
                    if healer is not None and not healer.dormant:
                        # Structured calls work, so the held text was prose; release it to the client.
                        for kind, value in healer.structured_tool_call_seen():
                            if kind == "text" and value:
                                turn.text.append(value)
                                yield _sse({"choices": [{"index": 0, "delta": {"content": value}}]})
                    turn.merge_structured(raw_calls)
                    stamps = _mcp_provenance_by_id(turn, allowed_tool_names, mcp_stamped_ids)
                    if stamps:
                        payload["_mcp_provenance"] = stamps
                        line = "data: " + json.dumps(payload, separators = (",", ":"))

                if healer is None or healer.dormant or not isinstance(content, str) or not content:
                    plain = _delta_text(content)
                    if plain:
                        turn.text.append(plain)
                    if hold_final:
                        now, held_final = _split_turn_end(payload, choice, delta)
                        if now is not None:
                            yield now
                    else:
                        yield line
                    continue

                released: list[str] = []
                for kind, value in healer.feed(content):
                    if kind == "text":
                        if value:
                            released.append(value)
                    elif kind == "tool_call":
                        turn.healed.append(value)
                visible = "".join(released)
                if visible:
                    turn.text.append(visible)
                if visible == content:
                    # Nothing was held back, the case for almost every chunk of ordinary prose
                    if hold_final:
                        now, held_final = _split_turn_end(payload, choice, delta)
                        if now is not None:
                            yield now
                    else:
                        yield line
                    continue
                # Withholding is normal mid-block; drop the chunk only when it carries nothing else worth relaying.
                if visible or turn.finish_reason is not None or len(delta) > 1:
                    if hold_final:
                        healed_delta = {
                            key: value for key, value in delta.items() if key != "content"
                        }
                        if visible:
                            healed_delta["content"] = visible
                        now, held_final = _split_turn_end(payload, choice, healed_delta)
                        if now is not None:
                            yield now
                    else:
                        yield _rewrite_content(payload, choice, visible)

            else:
                if healer is not None:
                    for kind, value in healer.finalize():
                        if kind == "text":
                            if value:
                                turn.text.append(value)
                                yield _sse({"choices": [{"index": 0, "delta": {"content": value}}]})
                        elif kind == "tool_call":
                            turn.healed.append(value)

                # Arm without held_final: [DONE]-only lacks finish_reason; openai-node rejects it.
                if (
                    turn.healed
                    and turn.finish_reason not in ("length", "content_filter")
                    and policy.on_withheld_tool_call is not None
                ):
                    policy.on_withheld_tool_call()
                if held_final is not None:
                    yield held_final
                    held_final = None

        finally:
            # Release the upstream now; async-generator finalisation runs after the route closed.
            aclose = getattr(generator, "aclose", None)
            if aclose is not None:
                try:
                    await aclose()
                except (RuntimeError, GeneratorExit):
                    pass

        anchor = getattr(transport, "prompt_usage", None)
        if anchor is not None:
            anchor.record(
                transport.sent_messages, turn.usage if provider_error_line is None else None
            )
        if turn.usage is not None:
            parts = _usage_int(turn.usage, "prompt_tokens") + _usage_int(
                turn.usage, "completion_tokens"
            )
            if parts > _usage_int(turn.usage, "total_tokens"):
                turn.usage["total_tokens"] = parts
            _merge_usage(usage_totals, turn.usage)
            context = _pass_context_tokens(turn.usage)
            if context > 0:
                usage_totals["context_tokens"] = context

        # Runs on each turn end: a [DONE]-only turn has no finish_reason to mark its boundary.
        if policy.on_provider_turn_end is not None:
            policy.on_provider_turn_end()

        provider_failed = provider_error_line is not None
        retry_limit = _provider_retry_limit()
        if (
            provider_failed
            and provider_retries < retry_limit
            and _is_transient_provider_error(provider_error)
            # Only reasoning reached the client, so a retry duplicates nothing else.
            and not (
                turn.text
                or turn.by_index
                or turn.hosted_results
                or turn.provider_compaction
                or turn.reasoning_extra
            )
        ):
            provider_retries += 1
            logger.warning(
                "Provider stream failed (%s); retrying the model call (%d/%d)",
                provider_error,
                provider_retries,
                retry_limit,
            )
            yield _status_sse(
                _PROVIDER_RETRY_STATUS.format(attempt = provider_retries, limit = retry_limit)
            )
            delay = min(_PROVIDER_RETRY_BASE_S * 2 ** (provider_retries - 1), 30.0)
            deadline = time.monotonic() + delay
            beat = time.monotonic()
            while not cancel_event.is_set() and (left := deadline - time.monotonic()) > 0:
                await asyncio.sleep(min(left, 0.25))
                if time.monotonic() - beat >= TOOL_HEARTBEAT_INTERVAL_S:
                    beat = time.monotonic()
                    yield _SSE_KEEPALIVE
            yield _status_sse("")
            provider_turns -= 1
            continue
        if not provider_failed:
            provider_retries = 0
        if not provider_failed and turn.provider_compaction is not None:
            compaction_message = turn.compaction_replay_message()
            assert compaction_message is not None
            system_messages = [
                message
                for message in conversation
                if isinstance(message, dict) and message.get("role") == "system"
            ]
            conversation[:] = [
                *system_messages,
                compaction_message,
            ]
            # The partial this run resumed is inside the compaction now, and merging over the item would discard it.
            resumes_partial = False

        # stop is exempt: llama.cpp, vLLM finish valid calls with it; refusing disables them.
        truncated = not provider_failed and turn.finish_reason in ("length", "content_filter")
        if truncated and healer is not None and turn.healed:
            # Truncated calls must not run; give back the exact healed span so the text survives, released at turn end since length is only known then.
            for healed_call in turn.healed:
                span = healer.promoted_source(healed_call.get("id", ""))
                if not span:
                    continue
                turn.text.append(span)
                yield _sse({"choices": [{"index": 0, "delta": {"content": span}}]})
        unrun_reason = None
        if provider_failed:
            # Healed calls have not been relayed.
            turn.healed.clear()
            unrun_reason = _TOOL_PROVIDER_FAILED
        elif truncated:
            unrun_reason = _TOOL_TRUNCATED
        elif tool_choice == "none":
            unrun_reason = _TOOL_CHOICE_NONE
        if unrun_reason is not None:
            # Close the relayed card via `calls` (runs nothing; mints ids for id-less calls).
            for raw_call in turn.calls(used_call_ids, painted_card_ids):
                unrun_id = raw_call.get("card_id") or raw_call.get("stream_id") or raw_call["id"]
                name = raw_call["function"]["name"]
                for card_line in _unrun_call_card(
                    tool_name = name,
                    tool_call_id = unrun_id,
                    arguments = {} if truncated or provider_failed else raw_call.get("arguments"),
                    result = unrun_reason,
                    provenance = _unrun_provenance(name, round_id + 1),
                ):
                    yield card_line
        # tool_choice none forbids calls, so a call echoed back anyway by the provider must not run.
        calls = [] if unrun_reason is not None else turn.calls(used_call_ids, painted_card_ids)
        if not calls:
            # Clear the badge only when a call was streamed, so the client closes the card of a refused call; [DONE]-only streams have no other boundary.
            if turn.by_index:
                yield _status_sse("")
            if provider_error_line is not None:
                yield provider_error_line
                break
            # A model that only announced a tool gets one nudge, as in the local loops.
            visible_answer = "".join(turn.text)
            # A turn that only thought leaves a blank reply (#23890): nudged once.
            thought_only = not visible_answer.strip() and bool("".join(turn.thought).strip())
            intent_text = "".join(turn.thought) if thought_only else visible_answer
            # A turn cut off at the output limit is not nudged: the next round's stop would hide the length stop.
            if (
                tools_available
                and not truncated
                and nudge_enabled(policy.nudge_tool_calls)
                and not controller.force_final_answer
                and reprompts < max_reprompts
                and (
                    not thought_nudged
                    if thought_only
                    else is_short_intent_without_action(visible_answer)
                )
                and not is_reprompt_repeat(intent_text, last_reprompt_text)
            ):
                reprompts += 1
                thought_nudged = thought_nudged or thought_only
                last_reprompt_text = intent_text
                stalled_hosted = turn.hosted_replay_text()
                if stalled_hosted:
                    # A hosted tool ran with no local call after it; this path skips the replay the reprompt relies on.
                    stalled_message: dict[str, Any] = {
                        "role": "assistant",
                        "content": visible_answer,
                    }
                    if turn.reasoning_extra:
                        # Gemini 3 needs the text part's thoughtSignature on replay.
                        stalled_message["extra_content"] = turn.reasoning_extra
                    _append_hosted_replay(stalled_message, stalled_hosted)
                    append_assistant_turn(
                        conversation,
                        stalled_message,
                        # Merge resumed partials: appending would split the turn mid-sentence.
                        continue_final_message = resumes_partial,
                    )
                _append_user_turn(conversation, reprompt_to_act_message(tool_hint))
                continue
            break

        round_id += 1
        assistant_tool_calls: list[dict[str, Any]] = []
        tool_messages: list[dict[str, Any]] = []
        noop_messages: list[dict[str, Any]] = []
        # Per result, so the per-result image quota is not spent on the first call of a batch.
        turn_mcp_images: list[list[dict[str, Any]]] = []
        turn_executed_real_tool = False

        started_fetches.clear()
        started_subagents: dict[int, Any] = {}
        # Read per batch: Ollama reports a window only once the first turn has loaded the model.
        window = await run.served_window() if run.served_window is not None else None
        controller.begin_batch()
        for call_index, call in enumerate(calls):
            if cancel_event.is_set():
                break
            # Before the gate: an exhausted call is replayed too, and only the decision's replay is guaranteed to parse.
            decision = controller.prepare_call(call)
            signed_provider_call = _signed_provider_call_for_replay(call)
            if not unlimited and remaining <= 0:
                for card_line in _unrun_call_card(
                    tool_name = call["function"]["name"],
                    tool_call_id = call.get("card_id") or call.get("stream_id") or call["id"],
                    arguments = decision.tool_start_payload()["arguments"],
                    result = _TOOL_BUDGET_EXHAUSTED,
                    provenance = _unrun_provenance(call["function"]["name"], round_id),
                ):
                    yield card_line
                # Each result replays with its call; OpenAI, Anthropic, Gemini reject orphans.
                exhausted_call = signed_provider_call or decision.as_assistant_tool_call()
                exhausted_extra = call.get("extra_content")
                if (
                    signed_provider_call is None
                    and isinstance(exhausted_extra, dict)
                    and exhausted_extra
                ):
                    exhausted_call["extra_content"] = exhausted_extra
                assistant_tool_calls.append(exhausted_call)
                tool_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "name": call["function"]["name"],
                        "content": _TOOL_BUDGET_EXHAUSTED,
                    }
                )
                continue
            # Every tool card must carry this round id, including the budget-exhausted card; the frontend groups reasoning by codexLocalToolRoundId.
            decision.provenance["round_id"] = round_id
            image_share = None
            if decision.should_execute and mcp_image is not None:
                image_share = await asyncio.to_thread(
                    mcp_image_share, decision.tool_name, decision.arguments, mcp_image
                )
                if image_share is not None:
                    decision = controller.reprepare_call(decision)
            if not decision.should_execute:
                completion = controller.record_noop(decision)
                if getattr(transport, "tool_result_only_continuation", False):
                    assistant_tool_calls.append(
                        signed_provider_call or decision.as_assistant_tool_call()
                    )
                    tool_messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": decision.tool_call_id,
                            "content": completion.model_message()["content"],
                        }
                    )
                else:
                    noop_messages.append(completion.model_message())
                # Close the provider-streamed card for enabled tools or it spins; an unknown tool gets no card, since that would advertise a tool the user switched off.
                if decision.action == "disabled":
                    continue
                for card_line in _unrun_call_card(
                    tool_name = decision.tool_name,
                    tool_call_id = (
                        call.get("card_id") or call.get("stream_id") or decision.tool_call_id
                    ),
                    arguments = decision.arguments,
                    result = (
                        _ASK_USER_SKIPPED
                        if decision.tool_name == ASK_USER_TOOL_NAME
                        and decision.action == "render_html_repeat"
                        else _TOOL_SKIPPED.get(decision.action, "Unsloth did not run this call.")
                    ),
                    provenance = decision.provenance,
                ):
                    yield card_line
                continue
            assistant_call = signed_provider_call or decision.as_assistant_tool_call()
            call_extra = call.get("extra_content")
            if signed_provider_call is None and isinstance(call_extra, dict) and call_extra:
                assistant_call["extra_content"] = call_extra
            assistant_tool_calls.append(assistant_call)

            name = decision.tool_name
            arguments = decision.arguments
            call_id = decision.tool_call_id
            # Same id for a call the provider named; for one it did not, the card answers to the id the client minted
            card_id = decision.card_id
            permission_mode, bypass_permissions = live_permissions.apply(
                permission_mode, bypass_permissions
            )
            python_analyses = PythonCallAnalyses() if name == "python" else None
            needs_confirmation = needs_tool_confirmation(
                confirm_tool_calls = confirm_tool_calls,
                bypass_permissions = bypass_permissions,
                permission_mode = permission_mode,
                name = name,
                arguments = arguments,
                is_high_risk = is_high_risk_tool_call,
                never_needs = never_needs_approval,
                sandbox_level = sandbox_level,
                session_id = session_id,
                thread_id = thread_id,
                python_analyses = python_analyses,
            )
            # Sending the user's image always asks, whatever the permission mode.
            needs_confirmation = needs_confirmation or image_share is not None
            strict_isolation = requires_os_isolation(
                confirm_tool_calls = confirm_tool_calls,
                bypass_permissions = bypass_permissions,
                permission_mode = permission_mode,
                name = name,
                arguments = arguments,
                prompted = needs_confirmation,
                is_high_risk = is_high_risk_tool_call,
                sandbox_level = sandbox_level,
                python_analyses = python_analyses,
            )
            approval_id = new_approval_id() if needs_confirmation else ""
            decision_slot = (
                begin_tool_decision(session_id, approval_id) if needs_confirmation else None
            )
            bind_permission_upgrade(decision_slot, live_permissions, eligible = image_share is None)
            if needs_confirmation:
                note_host_access(approval_id, name, arguments)

            connection = bind_mcp_approval(decision_slot, decision.tool_name)
            start_event = decision.tool_start_event()
            start_event["approval_id"] = approval_id
            start_event["awaiting_confirmation"] = needs_confirmation
            if image_share is not None:
                start_event["image_disclosure"] = image_share["disclosure"]
            if needs_confirmation:
                sandbox_paths = sandbox_paths_for_card(name, arguments, session_id, sandbox_level)
                if sandbox_paths is not None:
                    start_event["sandbox_paths"] = sandbox_paths
            denied = False
            try:
                # A gated call has not started, so it must not read as running.
                yield _status_sse(
                    awaiting_approval_status(name) if needs_confirmation else decision.status_text
                )
                yield _sse(start_event)
                verdict = None
                denied_reason = None
                if decision_slot is not None:
                    waiter = asyncio.ensure_future(
                        asyncio.to_thread(
                            wait_tool_decision, decision_slot, approval_id, cancel_event
                        )
                    )
                    try:
                        # Delay the first keepalive so the gated Allow/Deny card flushes on its own write before blocking.
                        done, _pending = await asyncio.wait(
                            {waiter}, timeout = _TOOL_APPROVAL_FLUSH_DELAY_S
                        )
                        while not done:
                            yield _SSE_KEEPALIVE
                            done, _pending = await asyncio.wait(
                                {waiter}, timeout = TOOL_HEARTBEAT_INTERVAL_S
                            )
                    finally:
                        if not waiter.done():
                            waiter.cancel()
                    verdict = waiter.result() if waiter.done() else None
                permission_mode, bypass_permissions = live_permissions.apply(
                    permission_mode, bypass_permissions
                )
                if bypass_permissions:
                    strict_isolation = False
                if verdict == "deny":
                    # Read decision_slot before it is dropped: it tells a user's refusal from an unanswered approval.
                    denied_reason = decision_reason(decision_slot)
                    decision_slot = None
                    denied = True
                elif verdict is not None:
                    yield _sse(decision.tool_approved_event(approval_id))
                    yield _status_sse(decision.status_text)
                if not denied:
                    decision_slot = None
            finally:
                if decision_slot is not None:
                    abort_tool_decision(decision_slot, approval_id)

            if denied:
                denial = decision.tool_denied_event(denied_reason)
                yield _sse(denial)
                denied_message: dict[str, Any] = {
                    "role": "tool",
                    "name": name,
                    "content": denial["result"],
                }
                if call_id:
                    denied_message["tool_call_id"] = call_id
                tool_messages.append(denied_message)
                # A denial is an answer, not a stall: never nudge after one.
                reprompts = max_reprompts
                continue

            # Only a call the user answered: the executor lets it reach the host paths it names.
            host_access_approved = verdict not in (None, "deny")

            def _invoke(
                output_callback: Any,
                call = decision,
                approved_connection = connection,
                approved = host_access_approved,
                strict = strict_isolation,
                share = image_share,
                index = call_index,
                sent_tools = active_tools,
                analyses = python_analyses,
            ) -> str:
                kwargs: dict[str, Any] = {
                    "cancel_event": cancel_event,
                    "timeout": None if tool_call_timeout >= 9999 else tool_call_timeout,
                    "session_id": session_id,
                    "thread_id": thread_id,
                    "rag_scope": rag_scope,
                    "disable_sandbox": bypass_permissions,
                }
                if website_policy:
                    kwargs["website_policy"] = website_policy
                # Run unasked only because the OS sandbox was on: refuse if it is not any more.
                if strict and accepts_kwarg(execute_tool, "tool_execution_mode"):
                    kwargs["tool_execution_mode"] = "required"
                elif runs_without_os_sandbox(call.tool_name, sandbox_level) and accepts_kwarg(
                    execute_tool, "tool_execution_mode"
                ):
                    kwargs["tool_execution_mode"] = "software"
                # Provider loops share the local catalogue selector, so search_conversation is advertised here too
                # once a thread has an archive and needs the same branch: the stored rows are the whole DAG, and Retry
                # leaves the replaced response in them.
                if accepts_kwarg(execute_tool, "conversation_branch"):
                    kwargs["conversation_branch"] = extend_live_branch()
                if approved and accepts_kwarg(execute_tool, "host_access_approved"):
                    kwargs["host_access_approved"] = True
                # 0, not the served window: tools would count with a local GGUF loaded at that window.
                if accepts_kwarg(execute_tool, "context_tokens"):
                    kwargs["context_tokens"] = 0
                if window and accepts_kwarg(execute_tool, "result_budget_tokens"):
                    if accepts_kwarg(execute_tool, "result_reader"):
                        kwargs["result_reader"] = result_reader_for(allowed_tool_names)
                    kwargs["result_budget_tokens"] = _result_budget_tokens(
                        window,
                        run.max_tokens,
                        getattr(transport, "sent_messages", None) or conversation,
                        controller.active_tools(include_deferred = not held),
                        turn,
                        calls,
                        tool_messages,
                        index,
                        sent_tools,
                    )
                if accepts_kwarg(execute_tool, "conversation_budget_tokens"):
                    try:
                        from core.rag import config as rag_config
                        kwargs["conversation_budget_tokens"] = max(
                            1, int(rag_config.CHUNK_TOKENS)
                        ) * max(1, int(rag_config.CONVERSATION_ARCHIVE_TOP_K))
                    except Exception:
                        pass
                if accepts_output_callback(execute_tool):
                    kwargs["output_callback"] = output_callback
                kwargs.update(search_images_kwargs(execute_tool, call.tool_name))
                if approved_connection is not None:
                    kwargs["mcp_approval"] = approved_connection
                if share is not None:
                    kwargs["mcp_image"] = share["image"]
                if analyses is not None and accepts_kwarg(execute_tool, "python_analyses"):
                    kwargs["python_analyses"] = analyses
                if offers_background_tasks(tools) and accepts_kwarg(
                    execute_tool, "background_tasks"
                ):
                    kwargs["background_tasks"] = True
                return execute_tool(call.tool_name, call.arguments, **kwargs)

            tool_stream: Any = started_fetches.pop(call_index, None)
            if tool_stream is not None and not (
                tool_stream.serves(decision)
                and not needs_confirmation
                and not strict_isolation
                and image_share is None
            ):
                # Not expected; its answer is not used.
                await _settle_started_stream(tool_stream, cancel_event)
                tool_stream = None
            spawner = policy.subagent_spawner
            if (
                tool_stream is None
                and spawner is not None
                and name == SUBAGENT_TOOL_NAME
                and UNPARSED_ARGUMENTS_KEY not in arguments
            ):
                handle = started_subagents.pop(call_index, None)
                if handle is not None and not handle.serves(arguments):
                    handle.cancel()
                    handle = None
                if handle is None:
                    handle = spawner.start(
                        arguments,
                        parent_run = run,
                        parent_policy = policy,
                        parent_cancel = cancel_event,
                        parent_permissions = live_permissions,
                    )
                # Start later spawn_subagent calls now; results still return in call order.
                in_flight_keys = {decision.key, *(h.key for h in started_subagents.values())}
                for next_index in range(call_index + 1, len(calls)):
                    if not (unlimited or remaining - (next_index - call_index) >= 1):
                        break
                    if next_index in started_subagents:
                        continue
                    follower_function = calls[next_index].get("function")
                    follower_name = (
                        follower_function.get("name")
                        if isinstance(follower_function, dict)
                        else None
                    )
                    if not isinstance(follower_name, str):
                        continue
                    follower_name = follower_name.strip()
                    # A question ends the turn, including when the controller heals its name.
                    if follower_name.lower().replace("-", "_") == ASK_USER_TOOL_NAME:
                        break
                    if follower_name != SUBAGENT_TOOL_NAME:
                        continue
                    spec = controller.prepare_call(calls[next_index])
                    if (
                        not spec.should_execute
                        or spec.tool_name != SUBAGENT_TOOL_NAME
                        or spec.key in in_flight_keys
                        or UNPARSED_ARGUMENTS_KEY in spec.arguments
                    ):
                        continue
                    follower_mode, follower_bypass = live_permissions.apply(
                        permission_mode, bypass_permissions
                    )
                    if needs_tool_confirmation(
                        confirm_tool_calls = confirm_tool_calls,
                        bypass_permissions = follower_bypass,
                        permission_mode = follower_mode,
                        name = spec.tool_name,
                        arguments = spec.arguments,
                        is_high_risk = is_high_risk_tool_call,
                        never_needs = never_needs_approval,
                        sandbox_level = sandbox_level,
                        session_id = session_id,
                        thread_id = thread_id,
                    ):
                        continue
                    started = spawner.start(
                        spec.arguments,
                        parent_run = run,
                        parent_policy = policy,
                        parent_cancel = cancel_event,
                        parent_permissions = live_permissions,
                    )
                    started.key = spec.key
                    in_flight_keys.add(spec.key)
                    started_subagents[next_index] = started
                tool_stream = handle.tool_stream()
            if tool_stream is None:
                # Same wrapper as local loops: live stdout for the card and a heartbeat keeping long calls alive.
                tool_stream = scoped_tool_stream(
                    _invoke,
                    tool_name = name,
                    tool_call_id = card_id,
                    cancel_event = cancel_event,
                )
            # Prefetch URL reads (new host, no approval, budget left, key free); order kept.
            current_host = _web_fetch_host(name, arguments)
            if current_host is not None and not cancel_event.is_set():
                in_flight_hosts = {current_host}
                in_flight_keys = {decision.key}
                for started in started_fetches.values():
                    in_flight_hosts.add(started.host)
                    in_flight_keys.add(started.decision.key)
                next_index = max(started_fetches, default = call_index) + 1
                while (
                    next_index < len(calls)
                    and len(in_flight_hosts) < _WEB_FETCH_CONCURRENCY
                    and (unlimited or remaining - (next_index - call_index) >= 1)
                ):
                    follower = calls[next_index]
                    function = follower.get("function")
                    raw_name = function.get("name") if isinstance(function, dict) else None
                    # By raw name first: preparing an MCP call can load tools.
                    if not isinstance(raw_name, str) or raw_name.strip() != "web_search":
                        break
                    spec = controller.prepare_call(follower)
                    host = _web_fetch_host(spec.tool_name, spec.arguments)
                    if (
                        not spec.should_execute
                        or host is None
                        or host in in_flight_hosts
                        or spec.key in in_flight_keys
                    ):
                        break
                    follower_mode, follower_bypass = live_permissions.apply(
                        permission_mode, bypass_permissions
                    )
                    if needs_tool_confirmation(
                        confirm_tool_calls = confirm_tool_calls,
                        bypass_permissions = follower_bypass,
                        permission_mode = follower_mode,
                        name = spec.tool_name,
                        arguments = spec.arguments,
                        is_high_risk = is_high_risk_tool_call,
                        never_needs = never_needs_approval,
                        sandbox_level = sandbox_level,
                        session_id = session_id,
                        thread_id = thread_id,
                    ) or requires_os_isolation(
                        confirm_tool_calls = confirm_tool_calls,
                        bypass_permissions = follower_bypass,
                        permission_mode = follower_mode,
                        name = spec.tool_name,
                        arguments = spec.arguments,
                        prompted = False,
                        is_high_risk = is_high_risk_tool_call,
                        sandbox_level = sandbox_level,
                    ):
                        break
                    started_fetches[next_index] = _StartedToolStream(
                        scoped_tool_stream(
                            partial(
                                _invoke,
                                call = spec,
                                approved = False,
                                strict = False,
                                share = None,
                                analyses = None,
                            ),
                            tool_name = spec.tool_name,
                            tool_call_id = spec.card_id,
                            cancel_event = cancel_event,
                        ),
                        spec,
                        cancel_event,
                    )
                    in_flight_hosts.add(host)
                    in_flight_keys.add(spec.key)
                    next_index += 1
            outcome: dict[str, Any] = {}
            step_task: Any = None
            try:
                while True:
                    if cancel_event.is_set():
                        # A tool ignoring the cancel event would heartbeat forever; let the bounded drain join it.
                        break
                    step_task = asyncio.create_task(
                        asyncio.to_thread(_advance_tool_stream, tool_stream, outcome)
                    )
                    # wait, not await: cancelling must leave the worker pending for the drain.
                    await asyncio.wait({step_task})
                    event = step_task.result()
                    step_task = None
                    if event is _STEP_DONE:
                        break
                    if isinstance(event, dict) and event.get("type") == "heartbeat":
                        yield _SSE_KEEPALIVE
                    else:
                        yield _sse(event)
                if "result" in outcome:
                    result = outcome["result"]
                elif cancel_event.is_set():
                    # Not an empty string: that records a successful empty result for an abandoned tool whose side effects may already have run.
                    result = _TOOL_CANCELLED
                else:
                    result = ""
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - reported back to the model
                result = f"Error: tool raised an exception: {exc}"
            finally:
                await _drain_step_task(step_task, cancel_event)
                tool_stream.close()

            completion = controller.record_result(decision, result)
            # Counted even on failure, since a failed call may have had side effects; counted per call.
            if not unlimited:
                remaining -= 1
            turn_executed_real_tool = True
            executed_any = True
            last_reprompt_text = ""
            yield _sse(completion.tool_end_event())
            tool_messages.append(completion.tool_message())
            # Only for a vision target, and off the loop: the envelope is a 12 MB json-load that a text-only run would discard anyway.
            _completion_images = (
                await asyncio.to_thread(completion.mcp_images) if run.supports_vision else []
            )
            if _completion_images:
                turn_mcp_images.append(_completion_images)

        # Only a cancelled batch leaves these; never recorded.
        for started in started_fetches.values():
            await _settle_started_stream(started, cancel_event)
        started_fetches.clear()
        # Stop started subagents whose call never ran (cancelled batch, spent budget).
        for handle in started_subagents.values():
            handle.cancel()
        started_subagents.clear()

        yield _status_sse("")

        assistant_message: dict[str, Any] = {
            "role": "assistant",
            # Markup never replays: the call is carried structurally below.
            "content": strip_tool_markup(
                "".join(turn.text), final = True, enabled_tool_names = allowed_tool_names
            ),
        }
        if turn.reasoning:
            assistant_message["reasoning_content"] = "".join(turn.reasoning)
        if turn.reasoning_extra:
            assistant_message["extra_content"] = turn.reasoning_extra
        # Replay provider-hosted tool output as text, or the follow-up answers from local results alone; native shapes differ per provider.
        _append_hosted_replay(assistant_message, turn.hosted_replay_text())
        if assistant_tool_calls:
            assistant_message["tool_calls"] = assistant_tool_calls
        if assistant_message["content"] or assistant_tool_calls:
            append_assistant_turn(
                conversation,
                assistant_message,
                continue_final_message = resumes_partial,
            )
        conversation.extend(tool_messages)
        # After the results so a no-op never splits a call from them; merged to keep roles alternating.
        _append_user_turn(
            conversation,
            "\n\n".join(dict.fromkeys(message["content"] for message in noop_messages)),
        )
        if turn_mcp_images and run.supports_vision:
            # With several results "the tool call above" is ambiguous, so the block says so.
            from core.inference.mcp_images import DETACHED_IMAGE_TURN_TEXT
            _lead = DETACHED_IMAGE_TURN_TEXT if len(tool_messages) != 1 else None
            # Off the event loop: each image is decoded and re-encoded.
            await asyncio.to_thread(
                _append_mcp_images_owned,
                conversation,
                turn_mcp_images,
                loop_mcp_image_parts,
                _lead,
            )
        if controller.asked_user:
            break

        if turn_executed_real_tool:
            max_reprompts = _MAX_POST_TOOL_REPROMPTS
            reprompts = 0
            fruitless_turns = 0
        # A listing released in this round still owes the model the declared tools.
        elif not (held and controller.release_mcp_listing):
            fruitless_turns += 1
            if fruitless_turns >= _MAX_FRUITLESS_TURNS:
                # Stop once tools were requested twice with none runnable; another pass would only repeat it.
                break
        if remaining <= 0 and not unlimited and not controller.force_final_answer:
            if spent_budget_passes:
                # After the budget-gone nudge it asked for a tool anyway: allow one answer pass, then stop.
                break
            spent_budget_passes += 1
            # The tool catalog is gone from here on, so say why rather than let the next pass ask for a tool.
            if not getattr(transport, "tool_result_only_continuation", False):
                _append_user_turn(conversation, _BUDGET_EXHAUSTED_NUDGE)

    usage_line = _usage_chunk_line(model_name, usage_totals, last_timings)
    if usage_line is not None:
        yield usage_line
