# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""LlamaCppBackend: tool-calling agentic loop."""

from core.inference.answer_stops import usage_at_answer_stop
import hashlib
import httpx
import json
import re
import threading
import time

from typing import (
    Any,
    Callable,
    Generator,
    Optional,
)
from core.inference.tool_call_parser import (
    BUDGET_EXHAUSTED_NUDGE,
    RAG_MAX_SEARCHES_PER_TURN,
    RAG_SEARCH_CAP_NUDGE,
    RAG_SEARCH_TOOLS,
    _GEMMA_BARE_TC_PREFIX_RE,
    MAX_ACT_REPROMPTS as _MAX_REPROMPTS,
    NUDGE_TOOL_CALLS_STATUS as _NUDGE_TOOL_CALLS_STATUS,
    REPROMPT_MAX_CHARS as _REPROMPT_MAX_CHARS,
    TOOL_XML_SIGNALS as _SHARED_TOOL_XML_SIGNALS,
    StreamingMarkupStripper as _StreamingMarkupStripper,
    _balanced_brace_end,
    continue_after_length_message as _continue_after_length_message,
    is_reprompt_repeat as _is_reprompt_repeat,
    is_short_intent_without_action as _is_short_intent_without_action,
    reasoning_cap_spent_message as _reasoning_cap_spent_message,
    repeated_result_message as _repeated_result_message,
    reprompt_to_act_message as _reprompt_to_act_message,
    strip_tool_markup as _shared_strip_tool_markup,
    starved_result_message as _starved_result_message,
    thinking_exhausted_message as _thinking_exhausted_message,
    unfinished_thought_progress as _unfinished_thought_progress,
    blocked_bare_json_chain_may_continue,
    blocked_gemma_chain_may_continue,
    has_tool_signal,
    leading_bare_gemma_call_is_promotable,
    strip_leading_bare_json_call,
    strip_llama3_leading_sentinels,
)
from state.tool_approvals import (
    DECISION_EXPIRED,
    TOOL_APPROVAL_EXPIRED_MESSAGE,
    TOOL_REJECTED_MESSAGE,
    abort_tool_decision,
    begin_tool_decision,
    decision_reason,
    new_approval_id,
    note_host_access,
    sandbox_paths_for_card,
    wait_tool_decision,
)
from core.inference.tool_budget import DEFAULT_MAX_TOOL_CALLS_PER_MESSAGE
from core.inference.mcp_images import (
    DETACHED_IMAGE_TURN_TEXT as MCP_DETACHED_IMAGE_TURN_TEXT,
    IMAGE_TURN_TEXT as MCP_IMAGE_TURN_TEXT,
    MAX_MODEL_IMAGES as MCP_MAX_MODEL_IMAGES,
    MAX_TOTAL_MODEL_IMAGES as MCP_MAX_TOTAL_MODEL_IMAGES,
    append_image_turn as append_mcp_image_turn,
    mentions_images as mcp_images_mentioned_in,
    is_image_tool as mcp_is_image_tool,
    is_synthetic_image_turn as mcp_is_synthetic_image_turn,
)
from core.inference.tool_tasks import offers_background_tasks
from core.inference.tool_facts import (
    STEPWISE,
    repeatable,
)
from core.inference.tool_loop_controller import (
    TRUNCATED_TOOL_TURN_MESSAGE,
    ToolLoopController,
    _reruns_after_new_work,
    append_deferred_nudges,
    awaiting_approval_status,
    deferred_nudge_text,
    provisional_tool_provenance,
    reads_only,
    restore_replayed_tool_results,
    tool_call_limit_nudge,
    with_appended_text,
)
from core.inference.passthrough_healing import nudge_enabled as _nudge_enabled
from core.inference.context_window import (
    _reply_floor,
    compact_completed_tool_arguments,
    compact_executed_call_arguments,
    compact_refused_tool_arguments,
    estimate_messages_tokens_conservative,
    estimate_messages_tokens_dense,
    has_unpriced_media,
    messages_without_unpriced_media,
    prompt_budget,
    tool_result_budget,
    turn_is_servable,
)
from core.inference.repetition_guard import is_repetition_dominated
from core.inference.stream_errors import (
    is_tool_parse_rejection,
    stream_error_from_chunk,
)
from core.inference.llama_tool_schema import llama_grammar_tools
from core.inference.context_window import compact_newest_tool_arguments, turn_overflow_tokens
from core.inference.marco_reasoning import repair_marco_reasoning_stream
from core.inference.stream_errors import stopping_word_from_chunk
from .answer_artifacts import (
    _has_answer_artifact,
    _text_outside_think,
)
from .compaction import (
    _DEFAULT_MAX_TOKENS_FLOOR,
    _archive_and_recall,
    _archive_is_degraded,
    _backend_supports_tools,
    _boundary_metadata,
    _can_reset_epoch,
    _compaction_change_note,
    _compaction_fit_kwargs,
    _compaction_reporter,
    _conversation_recall_reserve,
    _effective_headroom_ratio,
    _fit_with_instruction_pins,
    _keeps_compaction_boundary,
    _memory_tool_withheld,
    _message_with_call,
    _records_boundary,
    _request_uses_checkpoint,
    _retrieval_budget,
    _sticky_compaction_details,
    _with_transcript_link,
)
from .core_types import (
    _ANSWER_STOPS_RELEASED,
    _answer_stops_release,
    _LlamaStreamCancelled,
    _apply_seeded_llama_request,
    _report_stopping_word,
)
from .log import (
    logger,
)
from .timings import (
    _backfill_usage_from_timings,
    _context_usage_event,
    _join_thoughts,
    _perf_callback_wants_timings,
    _report_live_llama_timings,
    _structured_calls_complete,
    _with_reasoning_tokens,
)
from .tool_loop_text import (
    _CONTINUE_AFTER_LENGTH_STATUS,
    _CONTINUE_TRUNCATED_ANSWER_STATUS,
    _FINAL_ANSWER_RETRY_NUDGE,
    _FINAL_ANSWER_TOOL_LIMIT_MESSAGE,
    _LEAD_RAW_THINK_RE,
    _MAX_IDENTICAL_TOOL_RESULTS,
    _MAX_LENGTH_CONTINUATIONS,
    _MAX_TOOL_CALLS_PER_TURN,
    _MIN_USEFUL_RESULT_TOKENS,
    _PROVISIONAL_ARGS_MIN_CHARS,
    _UNSET,
    _exact_tool_replay_enabled,
    _finalize_reasoning_only_cumulative,
    _gguf_active_tool_names,
    _gguf_has_genuine_tool_signal,
    _gguf_rehearsal_signal_pos,
    _held_rehearsal_tail_len,
    _is_rehearsal_prefix,
    _is_window_notice,
    _mcp_image_tokens,
    _message_digest,
    _note_before_envelopes,
    _open_live_tool_turn,
    _quote_cut_event,
    _should_suppress_forced_no_tool_output,
    _sniff_text_tool_name,
    _splice_live_tool_turns,
    _with_banned_token,
    _with_template_extras,
    client_tool_calls_in,
)


class _ToolLoopMixin:
    # ── Tool-calling agentic loop ──────────────────────────────

    def generate_chat_completion_with_tools(
        self,
        messages: list[dict],
        tools: list[dict],
        replayed_image_parts: "tuple" = (),
        temperature: float = 0.6,
        top_p: float = 0.95,
        top_k: int = 20,
        min_p: float = 0.01,
        max_tokens: Optional[int] = None,
        repetition_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        frequency_penalty: float = 0.0,
        logit_bias: Optional[dict] = None,
        stop: Optional[list[str]] = None,
        cancel_event: Optional[threading.Event] = None,
        enable_thinking: Optional[bool] = None,
        reasoning_effort: Optional[str] = None,
        preserve_thinking: Optional[bool] = None,
        # False when the caller knows the history held reasoning its conversion dropped.
        replay_preserve_thinking: bool = True,
        continue_final_message: bool = False,
        max_tool_iterations: int = DEFAULT_MAX_TOOL_CALLS_PER_MESSAGE,
        auto_heal_tool_calls: bool = True,
        nudge_tool_calls: Optional[bool] = None,
        tool_call_timeout: int = 300,
        session_id: Optional[str] = None,
        thread_id: Optional[str] = None,
        rag_scope: Optional[dict] = None,
        seed: Optional[int] = None,
        disable_parallel_tool_use: bool = False,
        confirm_tool_calls: bool = False,
        bypass_permissions: bool = False,
        permission_mode: Optional[str] = None,
        promote_reasoning_only: bool = True,
        perf_callback: Optional[Callable[[dict], None]] = None,
        reasoning_provenance: Optional[dict] = None,
        context_overflow: Optional[str] = None,
        context_policy: Optional[str] = None,
        compaction_headroom_ratio: Optional[float] = None,
        tool_choice: Any = None,
        # Append new params only: no bare *, so inserting rebinds positional args. MAY BLOCK for KV room; called at each round top so admission sees actual occupancy.
        on_conversation_grew: Optional[Callable[[list], None]] = None,
        on_decode_slot: Optional[Callable[[str, int], None]] = None,
        thinking_budget_tokens: Optional[int] = None,
        mcp_image = None,
        deduplicate_tool_calls: bool = True,
        instruction_anchor_ids = None,
        sandbox_level: Optional[str] = None,
        compact_context: bool = False,
        website_policy: Optional[dict] = None,
        live_permissions = None,
        chat_template_kwargs: Optional[dict] = None,
        mcp_match_exchange: Optional[dict] = None,
        record_cut_thought: bool = True,
        client_tool_names: Optional[frozenset] = None,
    ) -> Generator[dict, None, None]:
        """
        Agentic loop: let the model call tools, execute them, and continue.

        permission_mode: "ask" confirms every call (with confirm_tool_calls),
        "auto" only pauses calls detected as potentially unsafe, "off" never
        pauses (sandbox stays on), "full" is the same as bypass_permissions.
        Unset/unknown behaves as "ask".

        Yields dicts:
          {"type": "status", "text": "Searching: ..."/"Reading: ..."}   -- tool status updates
          {"type": "content", "text": "token"}            -- streamed content tokens (cumulative)
          {"type": "reasoning", "text": "token"}          -- streamed reasoning tokens (cumulative)
        """
        _model_key = getattr(self, "_model_identifier", None)
        _incoming_digests = (
            [_message_digest(message) for message in messages]
            if thread_id and _exact_tool_replay_enabled()
            else None
        )
        if _incoming_digests is not None:
            messages = _splice_live_tool_turns(thread_id, messages, _incoming_digests, _model_key)
        _caller_promote_reasoning_only = promote_reasoning_only
        if replay_preserve_thinking:
            preserve_thinking = self._replay_preserve_thinking(
                preserve_thinking, messages, enable_thinking, reasoning_effort
            )
        messages = self._without_promoted_thought_echo(messages, preserve_thinking)
        from core.inference.tool_stream_exec import (
            accepts_kwarg,
            accepts_output_callback,
            search_images_kwargs,
            stream_tool_execution,
        )
        from core.inference.studio_tool_loop import _WEB_FETCH_CONCURRENCY, _web_fetch_host
        from core.inference.tools import (
            _PAGE_CONTEXT_SHARE,
            StartedUrlRead,
            build_rag_autoinject,
            compaction_receipt_field,
            execute_tool,
            PythonCallAnalyses,
            has_text_only_provisional_card,
            is_high_risk_tool_call,
            mcp_image_share,
            mcp_image_targets,
            never_needs_approval,
        )
        from core.inference.mcp_image import note_attached_image

        # full and bypass_permissions are one switch, first wins; off keeps the sandbox but never prompts; unset defaults to auto; unknown falls back to ask.
        from state.tool_policy import (
            account_tool_stream,
            needs_tool_confirmation,
            normalize_sandbox_level,
            normalize_tool_permissions,
            require_tool_access,
            requires_os_isolation,
            runs_without_os_sandbox,
            tool_call_may_prompt,
        )

        permission_mode, bypass_permissions = normalize_tool_permissions(
            permission_mode, bypass_permissions
        )
        from state.tool_approvals import LiveToolPermissions, bind_permission_upgrade

        if live_permissions is None:
            live_permissions = LiveToolPermissions(session_id, cancel_event)
        sandbox_level = normalize_sandbox_level(sandbox_level)
        stream_tool_execution = account_tool_stream(stream_tool_execution)

        if not self.is_loaded:
            raise RuntimeError("llama-server is not loaded")

        if mcp_image is not None:
            messages = note_attached_image(
                messages, mcp_image_targets(_gguf_active_tool_names(tools))
            )
        conversation = restore_replayed_tool_results(messages)
        _live_turn = _open_live_tool_turn(thread_id, _incoming_digests, conversation, _model_key)
        # Seeded with tool results an explicit skill load relies on, so fitting keeps them.
        _rolling_anchor_ids: set[int] = set(instruction_anchor_ids or ())
        # Recall once per request, or each refit stacks more recalled turns.
        _conversation_recall_done = False
        # Apply the sticky boundary once; refits run on already-fitted history.
        _sticky_boundary_applied = False
        # Later fits run on the cut history, so the cut stays put even without a saved thread.
        _loop_cut = False
        # Estimator misses the tool catalogue and template framing; the offset corrects it.
        _prompt_token_offset: Optional[int] = None
        # This request's branch, kept aside before eviction or injection: the archive is keyed by
        # thread and stores the whole DAG (Retry keeps replaced responses as siblings), so recall
        # needs the live branch, which the client's messages identify; restored dicts are new, so
        # both lists match by identity.
        _request_branch: list[dict] = list(conversation)
        # Accumulates everything this request adds (conversation already lost earlier evictions); an
        # evicted tool exchange is archived, and filtered against client messages it looks abandoned
        # and is refused, losing a needed tool result.
        _live_branch: list[dict] = list(conversation)
        _live_branch_ids: set[int] = {id(message) for message in conversation}

        def _extend_live_branch(current: list[dict]) -> list[dict]:
            for message in current:
                if id(message) not in _live_branch_ids:
                    _live_branch_ids.add(id(message))
                    _live_branch.append(message)
            return _live_branch

        for message in reversed(conversation):
            if message.get("role") == "user":
                _rolling_anchor_ids.add(id(message))
                break

        _tool_card_by_message: dict[int, str] = {}
        # Feedback folded in after tool_end, reported so the client replays it.
        _model_note_events: list[dict] = []

        def _attach_internal_feedback_to_tool_result(feedback: str) -> bool:
            """Keep controller instructions inside the current tool exchange."""
            if not conversation or conversation[-1].get("role") != "tool":
                return False
            content = conversation[-1].get("content")
            if not isinstance(content, str):
                return False
            # Replaced, not mutated: a shallow copy means an in-place edit re-sends the nudge.
            previous = conversation[-1]
            conversation[-1] = {**previous, "content": f"{content}\n\n{feedback}"}
            card_id = _tool_card_by_message.pop(id(previous), None)
            if card_id:
                _tool_card_by_message[id(conversation[-1])] = card_id
                _model_note_events.append(
                    {
                        "type": "tool_model_note",
                        "tool_call_id": card_id,
                        "suffix": f"\n\n{feedback}",
                    }
                )
            return True

        # Forced first-pass RAG so doc questions do not lose to web_search; skipped only in ask mode, where retrieval would prompt.
        from core.inference.chat_template_helpers import (
            forced_tool_name,
            trailing_assistant_resume_kind,
            trailing_assistant_text,
        )

        initial_forced_name = forced_tool_name(tool_choice)
        if initial_forced_name and initial_forced_name not in _gguf_active_tool_names(tools):
            raise ValueError(
                f"Forced tool '{initial_forced_name}' is not enabled for this request."
            )

        # A resumed turn must keep the partial trailing; autoinject would move the boundary.
        _skip_autoinject = (
            tool_choice == "none"
            or (
                confirm_tool_calls
                and not bypass_permissions
                and permission_mode not in ("auto", "off")
            )
        ) or bool(
            continue_final_message and trailing_assistant_resume_kind(conversation) is not None
        )
        _auto = None if _skip_autoinject else build_rag_autoinject(conversation, rag_scope)
        if _auto:
            conversation.extend(_auto["messages"])
        _auto_satisfies_forced_choice = bool(_auto) and (
            tool_choice == "required" or forced_tool_name(tool_choice) == "search_knowledge_base"
        )
        # After the message, so the tool block heading the cached prompt stays put; a forced tool keeps its first call.
        _mcp_auto = None
        if (
            mcp_match_exchange
            and mcp_match_exchange.get("messages")
            and tool_choice != "none"
            and not initial_forced_name
            and not (
                continue_final_message and trailing_assistant_resume_kind(conversation) is not None
            )
            # Without a thought opener after tool results, the search would cost the reply its reasoning;
            # a knowledge-base search already ends the prompt in a tool result.
            and (
                _auto
                or not self._template_drops_thinking_after_tool_result(
                    enable_thinking, reasoning_effort, chat_template_kwargs, cancel_event
                )
            )
        ):
            _mcp_auto = mcp_match_exchange
            conversation.extend(_mcp_auto["messages"])

        _initial_searches_sent = False

        def _initial_search_events():
            nonlocal _initial_searches_sent
            if not _initial_searches_sent:
                _initial_searches_sent = True
                for exchange in (_auto, _mcp_auto):
                    if exchange:
                        yield from exchange["events"]

        _retry_whole_document = (
            not _skip_autoinject
            and context_overflow == "truncate_oldest"
            and bool(self._effective_context_length)
            and rag_scope
            and rag_scope.get("thread_id")
            and not rag_scope.get("kb_id")
            and rag_scope.get("whole_doc") is not False
            and (not (_auto and _auto.get("whole_document")) or _mcp_auto)
        )
        if not _retry_whole_document:
            yield from _initial_search_events()

        _accumulated_completion_tokens = 0
        _loop_reasoning: list[str] = []
        _accumulated_predicted_ms = 0.0
        _accumulated_predicted_n = 0
        _stop_sequence = None
        # GGUF buffers reasoning; emit server-side timing before answer text.
        _reasoning_started_at: Optional[float] = None
        _reasoning_summary_emitted = False

        # Gate telling a genuine NAME[ARGS] rehearsal from inactive-name prose; built from the
        # ORIGINAL tools list so a spent one-shot still reads as a tool name. None = no gate.
        from core.inference.tools import mcp_loadable_specs

        # Plus the MCP tools a search can load mid-turn (#10997).
        _loadable_mcp = mcp_loadable_specs(tools)
        _loadable_mcp_names = set(_gguf_active_tool_names(_loadable_mcp))
        _detect_tools = list(tools or []) + _loadable_mcp
        _enabled_names_gate = set(_gguf_active_tool_names(_detect_tools)) if tools else None
        # Detection must see the same names as the strip gate (ORIGINAL list, incl. a spent
        # one-shot), else its repeat is stripped but never drained and the turn ends blank.

        def _reasoning_summary_event(started_at: float) -> dict:
            return {
                "type": "reasoning_summary",
                "duration_ms": round((time.monotonic() - started_at) * 1000.0),
            }

        # Enabled-name gate for the markerless Gemma strip (disabled/example
        # names stay visible). Set per iteration; None = pre-loop name-agnostic.
        _enabled_tool_names = None
        _lead_wrap = None

        def _lead_think_span(text: str) -> int:
            # The server's leading think block may quote </think>; markup stripping must not reach into it.
            if _lead_wrap is None or not text.startswith("<think>"):
                return 0
            end = len("<think>") + _lead_wrap["len"]
            return end + len("</think>") if text.startswith("</think>", end) else 0

        def _gemma_lead_promotable(text: str) -> bool:
            # Reads _enabled_tool_names at call time: it is rebound each tool iteration.
            return leading_bare_gemma_call_is_promotable(text, _enabled_tool_names)

        def _strip_tool_markup(
            text: str,
            *,
            final: bool = False,
            force: bool = False,
        ) -> str:
            if not (auto_heal_tool_calls or force):
                return text
            # Shared parser-side strip covers every family; tool_healing strip omits loop-only forms (python_tag, Mistral name) and would leak them into display.
            span = _lead_think_span(text)
            tail = text[span:]
            cleaned = _shared_strip_tool_markup(
                tail, final = final, enabled_tool_names = _enabled_names_gate
            )
            if span and final and cleaned:
                # A whole-text final strip never trimmed the answer's lead; streaming snapshots keep it.
                cleaned = tail[: len(tail) - len(tail.lstrip())] + cleaned
            return text[:span] + cleaned

        # Avoids quadratic rescans. Think blocks stay verbatim: a rehearsed call inside one must not be deleted.
        _streaming_stripper = _StreamingMarkupStripper(_enabled_names_gate)

        # Caller's continue_final_message is restored once a turn progresses; forced only to join one answer.
        _final_answer_stripper = _StreamingMarkupStripper(_enabled_names_gate, seg_final = False)

        def _final_answer_visible(
            cleaned: str,
            answer: str,
            *,
            at_end: bool = False,
        ):
            """Llama 3.x bare-JSON calls with tool_choice none: hold a leading ;-chain with an open
            peer (name pending), then drop enabled calls as tool rounds do; None means hold."""
            if not _enabled_names_gate or not cleaned.endswith(answer):
                return cleaned
            probe = strip_llama3_leading_sentinels(answer.lstrip())
            if not probe.startswith("{"):
                return cleaned
            if not at_end and len(probe) < _MAX_BARE_JSON_BUFFER:
                chain = probe
                while chain.startswith("{"):
                    end = _balanced_brace_end(chain, 0)
                    if end is None:
                        return None
                    chain = strip_llama3_leading_sentinels(chain[end + 1 :].lstrip()).lstrip(
                        " \t\n\r;"
                    )
            kept = strip_leading_bare_json_call(answer, _enabled_names_gate)
            if kept == answer:
                return cleaned
            return cleaned[: len(cleaned) - len(answer)] + kept

        def _answer_is_call_only(answer: str) -> bool:
            """Only calls, judged as the display strips them: markup and a leading Llama 3 bare-JSON call."""
            if not auto_heal_tool_calls or not answer.strip():
                return False
            # The strip also drops non-call text (a raw [THINK] block), so require a call outside the reasoning.
            lead = _LEAD_RAW_THINK_RE.sub("", answer[_lead_think_span(answer) :], count = 1).lstrip()
            gate = _enabled_names_gate
            if not has_tool_signal(lead) and not (
                gate
                and (
                    strip_leading_bare_json_call(lead, gate) != lead
                    or leading_bare_gemma_call_is_promotable(lead, gate)
                )
            ):
                return False
            kept = _LEAD_RAW_THINK_RE.sub("", _strip_tool_markup(answer, final = True), count = 1)
            if gate:
                kept = strip_leading_bare_json_call(kept.lstrip(), gate)
            return not kept.strip()

        def _strip_tool_markup_streaming(text: str, *, force: bool = False) -> str:
            if not (auto_heal_tool_calls or force):
                return text
            span = _lead_think_span(text)
            return text[:span] + _streaming_stripper.strip(text[span:])

        def _build_metadata_event(usage, timings, finish_reason):
            """Usage/timings metadata merged across iterations; None when nothing to report."""
            _fu = _backfill_usage_from_timings(usage, timings) or {}
            _fp = _fu.get("prompt_tokens", 0)
            _tc = _fu.get("completion_tokens", 0) + _accumulated_completion_tokens
            if not (usage or timings or _accumulated_completion_tokens or finish_reason):
                return None
            _mt = dict(timings) if timings else {}
            if _accumulated_predicted_ms or _accumulated_predicted_n:
                _mt["predicted_ms"] = _mt.get("predicted_ms", 0) + _accumulated_predicted_ms
                _mt["predicted_n"] = _mt.get("predicted_n", 0) + _accumulated_predicted_n
                if _mt["predicted_ms"] > 0:
                    _mt["predicted_per_second"] = _mt["predicted_n"] / (
                        _mt["predicted_ms"] / 1000.0
                    )
            _usage = {
                "prompt_tokens": _fp,
                "completion_tokens": _tc,
                "total_tokens": _fp + _tc,
            }
            # Earlier passes' completions are already inside _fp, so the context is _fp + this pass only.
            if _accumulated_completion_tokens:
                _usage["context_tokens"] = _fp + int(_fu.get("completion_tokens") or 0)
            # Keep cached_tokens (KV-cache hits) so the tool path reports them, not always 0.
            if _fu.get("prompt_tokens_details"):
                _usage["prompt_tokens_details"] = _fu["prompt_tokens_details"]
            return {
                "type": "metadata",
                "usage": _with_reasoning_tokens(
                    _usage, self.reasoning_tokens("".join(_loop_reasoning), _tc)
                ),
                "timings": _mt,
                "finish_reason": finish_reason,
                "stop_sequence": _stop_sequence,
            }

        def _flush_reasoning_and_buffer():
            """Close a live-streamed <think> block (or emit buffered reasoning as one block if it
            never streamed), then append the held content_buffer to the display."""
            nonlocal cumulative_display, in_thinking, _prov_entry, _buffer_in_display, _lead_wrap
            if in_thinking:
                cumulative_display += "</think>"
                in_thinking = False
                _prov_entry = None
            elif reasoning_accum:
                if reasoning_provenance is not None and not cumulative_display:
                    wrap = {"len": len(reasoning_accum)}
                    if _suppress_visible_output:
                        _withheld_wraps.append(wrap)
                    else:
                        reasoning_provenance["wrapped"] = reasoning_provenance.get("wrapped", 0) + 1
                        _lead_wrap = wrap
                        reasoning_provenance.setdefault("wraps", []).append(_lead_wrap)
                cumulative_display += "<think>" + reasoning_accum + "</think>"
            cumulative_display += content_buffer
            # Not cleared: callers measure len(content_buffer) right after; recorded in _buffer_in_display so the cancel flush does not re-add it.
            _buffer_in_display = True

        def _cancelled_hold_text() -> str:
            """Keeps display text the guards still hold, so a cancel does not drop a completed reply."""
            if _suppress_visible_output:
                return ""
            held = cumulative_display + ("" if _buffer_in_display else content_buffer)
            if not held:
                return ""
            cleaned = _strip_tool_markup(held, final = True, force = True)
            return cleaned if len(cleaned) > len(_last_emitted) else ""

        def _close_streamed_think() -> bool:
            """Close a live-streamed <think> before a tool call drains, so consumers lacking a
            reasoning extractor get a balanced block; returns True if caller should yield."""
            nonlocal cumulative_display, in_thinking, _last_emitted, _prov_entry
            if not in_thinking:
                return False
            cumulative_display += "</think>"
            in_thinking = False
            _prov_entry = None
            if len(cumulative_display) > len(_last_emitted) and not _suppress_visible_output:
                _last_emitted = cumulative_display
                return True
            return False

        def _looks_like_enabled_bare_json(text: str, enabled_tool_names: set) -> bool:
            """True when ``text`` opens with an ENABLED markerless bare-JSON call; an ordinary JSON answer returns False."""
            probe = strip_llama3_leading_sentinels(text.lstrip())
            if not (probe.startswith("{") and ('"name"' in probe or '"function"' in probe)):
                return False
            return strip_leading_bare_json_call(probe, enabled_tool_names) != probe

        # Sanitize at construction: structured tool_calls bypass the name gate; a tool dropped for unsafe markup must leave the controller or stay executable by name.
        from core.inference.chat_template_helpers import (
            neutralize_tool_descriptions as _neutralize_tool_descriptions,
        )

        controller_tools = (
            []
            if tool_choice == "none"
            else _neutralize_tool_descriptions(tools, None, self.markup_profile)
        )
        tool_controller = ToolLoopController(
            tools = controller_tools,
            auto_heal_tool_calls = auto_heal_tool_calls,
            deduplicate_tool_calls = deduplicate_tool_calls,
            session_id = session_id,
            thread_id = thread_id,
            loaded_mcp_tools = (mcp_match_exchange or {}).get("names", ()),
            client_tool_names = client_tool_names or (),
        )

        def _tool_succeeded(tool_name: str) -> bool:
            key_prefix = f"{tool_name}:"
            return any(
                record.executed and not record.is_error and record.key.startswith(key_prefix)
                for record in tool_controller.history
            )

        _MAX_BUFFER_CHARS = 32
        # Hold a leading ``{`` well past the 32-char XML cap until it balances (mirrors safetensors).
        _MAX_BARE_JSON_BUFFER = 16384
        _append_budget_exhausted_nudge = True
        # KB search cap per assistant turn; lives here as the controller is tool-agnostic.
        _kb_search_count = 0

        # ── Re-prompt on plan-without-action ─────────────────
        # Re-prompt once when the model states intent without a tool call; direct answers will not match. Pattern shared with tool_call_parser.INTENT_SIGNAL.
        _reprompt_count = 0
        # Budgeted apart from _reprompt_count so a pre-tool nudge can't spend it.
        _post_tool_reprompts = 0
        # Browser tasks span many steps: nudge budget is one per tool turn, not per request.
        _browser_turns = any(
            ((tool.get("function") or {}).get("name") in STEPWISE) for tool in (tools or [])
        )
        # Text that triggered the last nudge; if the retry restates it, stop.
        _last_reprompt_text = ""
        # Counts real tool turns so re-prompt slots don't extend the budget.
        _tool_iters_done = 0
        _forced_tool_call_pending = False
        # Turns cut off mid-thought: continue in a fresh turn with thinking off, the one setting that guarantees visible output; compaction cannot help.
        _length_continuations = 0
        _thought_before_retries = ""
        _effective_enable_thinking = enable_thinking
        # An explicit effort wins over enable_thinking, so clear it too.
        _effective_reasoning_effort = reasoning_effort
        # Restored once a turn gets somewhere: it is turned on to stitch ONE answer
        # back together, not for the rest of the request.
        _caller_continue_final_message = continue_final_message
        # Single-element lists so the nested execution scope can rebind them.
        _last_tool_result_key: list = [None]
        _identical_result_runs: list = [0]
        _starved_call: list = [False]
        # Batch of the latest rescue; later calls are priced the same way, or the room it left lands them just above the floor.
        _turn_rescued: list = [None]

        # Re-prompts don't use the caller's tool budget; only when tool iterations are allowed.
        _extra = _MAX_REPROMPTS + 1 if max_tool_iterations > 0 else 0
        # Request-owned; sweeps re-read every turn and rewrites depend only on text (#7066).
        from core.inference.chat_template_helpers import sweep_cache as _sweep_cache

        _markup_cache = _sweep_cache()

        def _sendable(messages, markup_cache):
            if _live_turn is not None:
                _live_turn["sent"] = list(messages)
            return neutralize_control_markup_in_messages(
                tool_controller.messages_to_send(messages), markup_cache, self.markup_profile
            )

        def _evict_until_it_fits(
            candidate,
            tools,
            reasoning_kw,
            continue_flag = False,
            protect = None,
        ):
            """Evicts older turns from a continuation one eviction short, using the plain fit only, not the full preflight (which would archive and recall again)."""
            if context_overflow != "truncate_oldest" or not self._effective_context_length:
                return None
            try:
                _fitted, _truncation = _fit_with_instruction_pins(
                    list(candidate),
                    context_length = self._effective_context_length,
                    # Room the continuation needs, not the caller's cap (a small cap overstates room).
                    max_tokens = max(
                        int(max_tokens or 0), _reply_floor(self._effective_context_length)
                    ),
                    count_tokens = lambda fitted: self.count_chat_tokens(
                        neutralize_control_markup_in_messages(
                            self._countable_messages(fitted),
                            _markup_cache,
                            self.markup_profile,
                        ),
                        None,
                        tools,
                        strict = True,
                        chat_template_kwargs = reasoning_kw,
                        continue_final_message = continue_flag,
                    ),
                    estimate_message = self._estimate_countable_message,
                    anchor_ids = (_rolling_anchor_ids | protect) if protect else _rolling_anchor_ids,
                )
            except Exception:
                logger.debug("continuation eviction: fit failed", exc_info = True)
                return None
            if not _truncation or not _truncation.get("dropped_messages"):
                return None
            logger.info(
                "Continuation did not fit; evicted %s older message(s) to try to keep it",
                _truncation.get("dropped_messages"),
            )
            # Reset each iteration: set when a reasoning retry was refused for the caller's allowance.
            return _fitted

        def _loop_continuation_fits(
            candidate,
            tools,
            reasoning_kw,
            continue_flag = False,
        ) -> bool:
            """Whether the retry's prompt still fits with the partial; an uncountable prompt fails open."""
            if not self._effective_context_length:
                return True
            try:
                _tokens = self.count_chat_tokens(
                    neutralize_control_markup_in_messages(
                        self._countable_messages(candidate),
                        _markup_cache,
                        self.markup_profile,
                    ),
                    None,
                    tools,
                    strict = True,
                    chat_template_kwargs = reasoning_kw,
                    # continue_final_message renders differently; price the request actually sent.
                    continue_final_message = continue_flag,
                )
            except Exception:
                logger.debug("in-loop continuation: prompt count failed", exc_info = True)
                return True
            return _tokens + _reply_floor(self._effective_context_length) <= (
                self._effective_context_length
            )

        def _loop_budget_left(spent_this_attempt: int) -> "Optional[int]":
            """What is left of the caller's own max_tokens, since the loop rebuilds it; None when unset."""
            if max_tokens is None:
                return None
            window = self._effective_context_length or 0
            if window and max_tokens >= window:
                return None
            return max(0, max_tokens - _accumulated_completion_tokens - spent_this_attempt)

        # A forced function applies until the model produces it; execution or denial resolves it.
        _forced_choice_resolved = _auto_satisfies_forced_choice
        # Continuations get a credit so they don't consume the caller's tool budget.
        # Holds the remaining output cap for the next iteration.
        _continuation_max_tokens: Optional[int] = None
        _continuation_credits = 0
        _MAX_CONTINUATION_CREDITS = _MAX_LENGTH_CONTINUATIONS * max(1, max_tool_iterations)
        # A fixed seed keeps the prompt cache once this run has sent a request (#10698).
        _prompt_sent = False
        # Resent on the final pass with tool_choice "none": tools head the system prompt.
        _last_sent_tools = None
        iteration = -1
        # Cap is across the whole conversation, seeded with already promoted images.
        loop_mcp_image_parts: list = list(replayed_image_parts)
        _compacts_images = bool(
            context_overflow == "truncate_oldest" and self._effective_context_length
        )

        def _round_tool_choice(active_tools):
            from core.inference.chat_template_helpers import (
                neutralize_tool_descriptions,
                reconciled_tool_choice,
            )

            # Drop unsafe-markup tools from execution too, not just from the prompt.
            safe_tools = neutralize_tool_descriptions(
                active_tools, _markup_cache, self.markup_profile
            )
            requested_choice = "auto" if tool_choice is None else tool_choice
            if _forced_choice_resolved and requested_choice not in ("auto", "none"):
                requested_choice = "auto"
            requested_choice = reconciled_tool_choice(requested_choice, tools, safe_tools) or "auto"
            forced_name = forced_tool_name(requested_choice)
            if forced_name:
                matching_tools = [
                    tool
                    for tool in safe_tools
                    if (tool.get("function") or {}).get("name") == forced_name
                ]
                if matching_tools:
                    safe_tools = matching_tools
                    requested_choice = "required"
            return safe_tools, requested_choice, forced_name

        def _round_reasoning_kw():
            return _with_template_extras(
                self._request_reasoning_kwargs(
                    _effective_enable_thinking, _effective_reasoning_effort, preserve_thinking
                ),
                chat_template_kwargs,
            )

        def _fit_count_tokens(fitted, safe_tools, reasoning_kw):
            from core.inference.chat_template_helpers import neutralize_control_markup_in_messages
            return self.count_chat_tokens(
                neutralize_control_markup_in_messages(
                    self._countable_messages(fitted),
                    _markup_cache,
                    self.markup_profile,
                ),
                None,
                safe_tools,
                strict = True,
                chat_template_kwargs = reasoning_kw,
                continue_final_message = bool(
                    continue_final_message and trailing_assistant_resume_kind(fitted) is not None
                ),
                should_abort = lambda: bool(cancel_event and cancel_event.is_set()),
            )

        def _prefetch_fit_count(round_conversation, round_limit):
            if (
                context_overflow != "truncate_oldest"
                or not self._effective_context_length
                or self._effective_context_length <= 1
                or iteration >= round_limit
                or (cancel_event is not None and cancel_event.is_set())
            ):
                return None
            active_tools = tool_controller.active_tools()
            if not active_tools:
                return None
            # The fit's first count is then a newest window, not this whole history (#21257).
            if (
                sum(self._estimate_countable_message(m) for m in round_conversation)
                > 1.5 * self._effective_context_length
            ):
                return None
            safe_tools = _round_tool_choice(active_tools)[0]
            reasoning_kw = _round_reasoning_kw()

            def _count() -> None:
                try:
                    _fit_count_tokens(list(round_conversation), safe_tools, reasoning_kw)
                except Exception:
                    logger.debug("fit count prefetch failed", exc_info = True)

            worker = threading.Thread(target = _count, name = "fit-count-prefetch", daemon = True)
            worker.start()
            return worker

        while True:
            iteration += 1
            while _model_note_events:
                yield _model_note_events.pop(0)
            _fit_count_prefetch = None
            # Not per append: six sites grow it; all pass here before the cache must hold it.
            if on_conversation_grew is not None:
                try:
                    _fit_count_prefetch = _prefetch_fit_count(
                        conversation, max_tool_iterations + _extra + _continuation_credits
                    )
                except Exception:
                    logger.debug("fit count prefetch failed to start", exc_info = True)
                try:
                    on_conversation_grew(conversation)
                except Exception:  # accounting must never break a run in progress
                    logger.debug("tool loop recost failed", exc_info = True)
            if iteration >= max_tool_iterations + _extra + _continuation_credits:
                yield from _initial_search_events()
                break
            if cancel_event is not None and cancel_event.is_set():
                return
            # Whether this turn ran a tool; a no-op-only turn stays False and doesn't consume budget.
            _turn_executed_real_tool = False
            # Set when a reasoning retry was refused because the CALLER's allowance was
            # spent rather than the window. Per iteration: it describes this turn only.
            _reasoning_cap_spent = False

            active_tools = tool_controller.active_tools()
            if not active_tools:
                yield from _initial_search_events()
                _append_budget_exhausted_nudge = False
                break
            from core.inference.chat_template_helpers import neutralize_tool_descriptions

            safe_tools, requested_choice, forced_name = _round_tool_choice(active_tools)
            # Gate the markerless bare-JSON form on enabled names so an ordinary JSON answer isn't misread as a call.
            _enabled_tool_names = {
                (tool.get("function") or {}).get("name")
                for tool in safe_tools
                if (tool.get("function") or {}).get("name")
            } | (set() if forced_name else _loadable_mcp_names)
            # Shared signal tuple so GGUF BUFFERING wakes on every format the parser knows (like safetensors).
            _tool_xml_signals = _SHARED_TOOL_XML_SIGNALS

            # Stream to spot tool signals in the first 1-2 chunks; no non-streaming penalty.
            from core.inference.chat_template_helpers import (
                append_assistant_turn,
                neutralize_control_markup,
                neutralize_control_markup_in_messages,
            )

            _reasoning_kw = _round_reasoning_kw()
            # On a continuation only the remainder of the caller's cap; read before the payload.
            _iteration_max_tokens = (
                _continuation_max_tokens if _continuation_max_tokens is not None else max_tokens
            )
            _preflight_context_length = None
            _preflight_succeeded = False
            if context_overflow == "truncate_oldest" and self._effective_context_length:
                _preflight_context_length = self._effective_context_length
                try:
                    _before_fit = conversation
                    _iteration_can_reset = _can_reset_epoch(
                        thread_id,
                        _backend_supports_tools(self),
                        tools_withheld = _memory_tool_withheld(thread_id, tools),
                    )
                    # The saved boundary and /compact both apply once, to the loop's first fit.
                    _iteration_force_reset = compact_context and not _sticky_boundary_applied
                    _iteration_sticky, _iteration_sticky_is_checkpoint, _iteration_sticky_manual = (
                        (0, True, False)
                        if _sticky_boundary_applied
                        else _sticky_compaction_details(
                            thread_id,
                            _request_branch,
                            context_policy = context_policy,
                            can_reset = _iteration_can_reset,
                            compaction_headroom_ratio = compaction_headroom_ratio,
                        )
                    )
                    # Join before the fit: it cuts oversized attachments in place.
                    if _fit_count_prefetch is not None:
                        _fit_count_prefetch.join()
                    conversation, truncation = _fit_with_instruction_pins(
                        conversation,
                        on_compacting = _compaction_reporter(perf_callback),
                        context_length = self._effective_context_length,
                        max_tokens = _iteration_max_tokens,
                        count_tokens = lambda fitted: _fit_count_tokens(
                            fitted, safe_tools, _reasoning_kw
                        ),
                        estimate_message = self._estimate_countable_message,
                        anchor_ids = _rolling_anchor_ids,
                        checkpoint_source = _request_branch,
                        keeps_boundary = _loop_cut or _keeps_compaction_boundary(thread_id),
                        can_reset = _iteration_can_reset,
                        recall_offered = "search_conversation" in (_enabled_tool_names or ()),
                        reserve_tokens = _conversation_recall_reserve(thread_id),
                        sticky_dropped = _iteration_sticky,
                        sticky_is_checkpoint = _iteration_sticky_is_checkpoint,
                        sticky_manual = _iteration_sticky_manual,
                        force_reset = _iteration_force_reset,
                        **_compaction_fit_kwargs(context_policy, compaction_headroom_ratio),
                    )
                    # Accounted for in this request now, whatever the fit decided.
                    _sticky_boundary_applied = True
                    _loop_cut = _loop_cut or bool(truncation and truncation.get("dropped_messages"))
                    _fit_recall_cap = float("inf")
                    if (
                        _retry_whole_document
                        and not _initial_searches_sent
                        and truncation
                        and truncation.get("fits")
                        and truncation.get("dropped_messages")
                        and not has_unpriced_media(conversation)
                    ):
                        try:
                            old_ids = {id(message) for message in (_auto or {}).get("messages", ())}
                            live_ids = {id(message) for message in conversation}
                            if not (_auto and _auto.get("whole_document") and old_ids <= live_ids):
                                base = [
                                    message
                                    for message in conversation
                                    if id(message) not in old_ids
                                ]
                                refreshed = build_rag_autoinject(
                                    base, rag_scope, whole_document_only = True
                                )
                                if refreshed:
                                    # Keep the document search before the MCP search in the prompt and stream.
                                    mcp_ids = {
                                        id(message)
                                        for message in (_mcp_auto or {}).get("messages", ())
                                    }
                                    at = next(
                                        (
                                            i
                                            for i, message in enumerate(base)
                                            if id(message) in mcp_ids
                                        ),
                                        len(base),
                                    )
                                    candidate = base[:at] + refreshed["messages"] + base[at:]
                                    measured = _fit_count_tokens(
                                        candidate, safe_tools, _reasoning_kw
                                    )
                                    # The ceilings bound what is sent, which carries the transcript link the fit leaves uncounted.
                                    linked = _with_transcript_link(candidate, thread_id)
                                    sent_tokens = (
                                        measured
                                        if linked is candidate
                                        else _fit_count_tokens(linked, safe_tools, _reasoning_kw)
                                    )
                                    # The fit's own target, also on a replay: headroom, plus the recall reserve a rolling fit holds back.
                                    budget = prompt_budget(
                                        self._effective_context_length, _iteration_max_tokens
                                    )
                                    headroom_line = budget - int(
                                        budget
                                        * _effective_headroom_ratio(compaction_headroom_ratio)
                                    )
                                    reserve = (
                                        _conversation_recall_reserve(thread_id)
                                        if not truncation.get("checkpoint")
                                        else 0
                                    )
                                    fitted_tokens = truncation["prompt_tokens_after"]
                                    # Growth stays under the unfitted prompt, which admission already priced.
                                    if measured <= fitted_tokens or sent_tokens <= min(
                                        headroom_line - reserve,
                                        truncation["prompt_tokens_before"],
                                    ):
                                        # A larger prompt leaves this fit's recall only the room under both ceilings.
                                        if measured > fitted_tokens:
                                            _fit_recall_cap = max(
                                                0,
                                                min(
                                                    headroom_line,
                                                    truncation["prompt_tokens_before"],
                                                )
                                                - sent_tokens,
                                            )
                                        _auto = refreshed
                                        conversation = candidate
                                        truncation["prompt_tokens_after"] = measured
                                        # A forced name stays forced: this fit priced and worded the prompt for that one tool.
                                        if tool_choice == "required":
                                            _forced_choice_resolved = True
                                            requested_choice = "auto"
                        except Exception:
                            logger.debug(
                                "Whole-document retry after compaction failed", exc_info = True
                            )
                    yield from _initial_search_events()
                    if truncation and truncation.get("fits"):
                        # Before recall injection, so both sides describe the same messages.
                        _prompt_token_offset = int(
                            truncation.get("prompt_tokens_after") or 0
                        ) - sum(self._estimate_countable_message(m) for m in conversation)
                    if truncation:
                        _recalled = _archive_and_recall(
                            conversation,
                            _before_fit,
                            branch_messages = _extend_live_branch(_before_fit),
                            query_messages = _request_branch,
                            thread_id = thread_id,
                            # Forge a tool exchange only when search_conversation is advertised.
                            style = (
                                "tool" if "search_conversation" in _enabled_tool_names else "inline"
                            ),
                            # Checkpoint recalls once on reset; rolling recalls per eviction.
                            force_recall = bool(truncation.get("checkpoint_started", True)),
                            # A rescued refusal may evict messages; archive them without recall.
                            recall_done = _conversation_recall_done or not truncation["fits"],
                            # Leave room for the answer appended on the next iteration.
                            recall_budget_tokens = min(
                                _retrieval_budget(
                                    self._effective_context_length,
                                    # As above: the cap this iteration will actually send.
                                    _iteration_max_tokens,
                                    truncation.get("prompt_tokens_after") or 0,
                                    reply_returns = True,
                                ),
                                _fit_recall_cap,
                            ),
                            count_tokens = lambda fitted: self.count_chat_tokens(
                                neutralize_control_markup_in_messages(
                                    self._countable_messages(fitted),
                                    _markup_cache,
                                    self.markup_profile,
                                ),
                                None,
                                safe_tools,
                                strict = True,
                                chat_template_kwargs = _reasoning_kw,
                            ),
                            cancel_check = lambda: bool(cancel_event and cancel_event.is_set()),
                            background = True,
                        )
                        conversation = _recalled["conversation"]
                        truncation = {**truncation, **_recalled["counts"]}
                        if _recalled["recalled"]:
                            _conversation_recall_done = True
                            # Anchor exactly what the injection added, not the last two messages.
                            for _message in _recalled["anchored"]:
                                _rolling_anchor_ids.add(id(_message))
                            for _ev in _recalled["events"]:
                                yield _ev
                    if truncation and _records_boundary(truncation):
                        truncation = {
                            **truncation,
                            **_boundary_metadata(
                                conversation, _request_branch, compaction_headroom_ratio
                            ),
                        }
                    # `fits` False too: it carries the does-not-fit diagnosis.
                    if truncation:
                        yield {"type": "context_truncated", **truncation}
                    _preflight_succeeded = True
                except Exception as exc:
                    logger.warning("Could not preflight the rolling context window: %s", exc)

            yield from _initial_search_events()
            payload = {
                # Re-run each iteration: tool results may contain forged turns.
                "messages": _sendable(conversation, _markup_cache),
                "stream": True,
                "stream_options": {"include_usage": True},
                "temperature": temperature,
                "top_p": top_p,
                "top_k": top_k if top_k >= 0 else 0,
                "min_p": min_p,
                "repeat_penalty": repetition_penalty,
                "presence_penalty": presence_penalty,
                "frequency_penalty": frequency_penalty,
            }

            # Progress events feed the first-token deadline; timings stay opt-in.
            payload["return_progress"] = True
            if on_decode_slot is not None:
                payload["verbose"] = True
                payload["response_fields"] = ["id_slot"]
            if _perf_callback_wants_timings(perf_callback):
                payload["timings_per_token"] = True
            if logit_bias:
                payload["logit_bias"] = logit_bias
            # An empty list would still advertise tool use.
            if _reasoning_kw is not None:
                payload["chat_template_kwargs"] = _reasoning_kw
            if safe_tools:
                grammar_tools = safe_tools
                if not forced_name and requested_choice != "none":
                    grammar_tools = neutralize_tool_descriptions(
                        tool_controller.active_tools(include_deferred = True),
                        _markup_cache,
                        self.markup_profile,
                    )
                payload["tools"] = llama_grammar_tools(grammar_tools)
                payload["tool_choice"] = requested_choice
                if grammar_tools != safe_tools:
                    # The parser needs discovered names; the template keeps its cached declaration.
                    payload["chat_template_kwargs"] = {
                        **(_reasoning_kw or {}),
                        "tools": llama_grammar_tools(safe_tools),
                    }
                _last_sent_tools = safe_tools
            if thinking_budget_tokens is not None:
                payload["thinking_budget_tokens"] = thinking_budget_tokens
            # Re-checked each turn: after a tool result the partial is no longer trailing.
            _resume_kind = (
                trailing_assistant_resume_kind(conversation) if continue_final_message else None
            )
            if _resume_kind is not None:
                payload["continue_final_message"] = True
                payload["add_generation_prompt"] = False
            _resumed_reasoning = (
                conversation[-1]["reasoning_content"] if _resume_kind == "reasoning_content" else ""
            )
            payload["max_tokens"] = (
                max_tokens
                if max_tokens is not None
                else (self._effective_context_length or _DEFAULT_MAX_TOKENS_FLOOR)
            )
            # A continuation spends the caller's output budget once, not per attempt.
            if _continuation_max_tokens is not None:
                payload["max_tokens"] = _continuation_max_tokens
                _continuation_max_tokens = None
            answer_stops = self._answer_stops(stop, enable_thinking)
            if answer_stops is not None:
                payload["timings_per_token"] = True
            elif stop:
                payload["stop"] = stop
                _report_stopping_word(payload)
            _apply_seeded_llama_request(payload, seed, reuse_prompt_cache = _prompt_sent)
            _prompt_sent = True

            _respawn_truncations: list[dict] = []

            def _refit_iteration_after_respawn() -> None:
                nonlocal conversation, _loop_cut
                _before_respawn_fit = conversation
                if (
                    _preflight_context_length is None
                    or not self._effective_context_length
                    or (
                        _preflight_succeeded
                        and _preflight_context_length == self._effective_context_length
                    )
                ):
                    return
                if max_tokens is None:
                    payload["max_tokens"] = self._effective_context_length
                try:
                    conversation, truncation = _fit_with_instruction_pins(
                        conversation,
                        on_compacting = _compaction_reporter(perf_callback),
                        context_length = self._effective_context_length,
                        max_tokens = _iteration_max_tokens,
                        count_tokens = lambda fitted: self.count_chat_tokens(
                            neutralize_control_markup_in_messages(
                                self._countable_messages(fitted),
                                _markup_cache,
                                self.markup_profile,
                            ),
                            None,
                            safe_tools,
                            strict = True,
                            chat_template_kwargs = _reasoning_kw,
                            continue_final_message = bool(
                                continue_final_message
                                and trailing_assistant_resume_kind(fitted) is not None
                            ),
                            should_abort = lambda: bool(cancel_event and cancel_event.is_set()),
                        ),
                        estimate_message = self._estimate_countable_message,
                        anchor_ids = _rolling_anchor_ids,
                        checkpoint_source = _request_branch,
                        keeps_boundary = _loop_cut or _keeps_compaction_boundary(thread_id),
                        can_reset = _can_reset_epoch(
                            thread_id,
                            _backend_supports_tools(self),
                            tools_withheld = _memory_tool_withheld(thread_id, tools),
                        ),
                        recall_offered = "search_conversation" in (_enabled_tool_names or ()),
                        **_compaction_fit_kwargs(context_policy, compaction_headroom_ratio),
                    )
                    _loop_cut = _loop_cut or bool(truncation and truncation.get("dropped_messages"))
                    # Record here: the reopened stream raises before forwarding sees the refusal.
                    from core.inference import context_refusal  # noqa: PLC0415

                    context_refusal.record_fit(truncation)
                    if truncation:
                        # Cards with a first tool_args event; later fragments stream so big payloads don't look frozen.
                        truncation.update(
                            _archive_and_recall(
                                conversation,
                                _before_respawn_fit,
                                thread_id = thread_id,
                                style = "inline",
                                recall_done = True,
                                branch_messages = _extend_live_branch(conversation),
                                cancel_check = lambda: bool(cancel_event and cancel_event.is_set()),
                                background = True,
                            )["counts"]
                        )
                    payload["messages"] = _sendable(conversation, _markup_cache)
                    if truncation:
                        if _records_boundary(truncation):
                            truncation.update(
                                _boundary_metadata(
                                    conversation, _request_branch, compaction_headroom_ratio
                                )
                            )
                        # Report every shortened retry, including a rescued refusal.
                        _respawn_truncations.append(truncation)
                except Exception as exc:
                    logger.warning("Could not refit rolling context after respawn: %s", exc)
                    raise

            try:
                # ── Speculative buffer state machine ──────────────────
                # BUFFERING: hold content, check for tool signals
                # STREAMING: no tool, yield tokens; DRAINING: tool found, consume silently
                _S_BUFFERING = 0
                _S_STREAMING = 1
                _S_DRAINING = 2

                detect_state = _S_BUFFERING
                content_buffer = ""  # Raw content held during BUFFERING
                _buffer_in_display = False
                content_accum = ""  # All content tokens (for tool parsing)
                reasoning_accum = ""
                _prov_entry = _lead_wrap = None
                _withheld_wraps = []
                # Time each reasoning pass so final answers can replace tool timing.
                _reasoning_started_at = None
                _reasoning_summary_emitted = False
                _deferred_reasoning_summary = None
                cumulative_display = ""  # Cumulative yielded text (with <think>)
                _streaming_stripper.reset()
                in_thinking = False
                has_content_tokens = False
                tool_calls_acc = {}  # Structured delta.tool_calls fragments
                # accumulator key each index maps to now, (index, call_id) after a fork
                tool_calls_open_key: dict[Any, Any] = {}
                tool_calls_synthetic_ids: set[Any] = set()  # slots still on a placeholder id
                has_structured_tc = False
                _iter_usage = None
                _iter_timings = None
                _iter_finish_reason = None
                _stream_done = False
                _last_emitted = ""
                provisional_started_tool_calls: dict[str, str] = {}
                resolved_provisional_tool_call_ids: set[str] = set()
                _suppress_visible_output = _forced_tool_call_pending
                # Same reply-room remainder as the preflight; whole-cap pricing would compact turns with room.
                arg_streamed_tool_call_ids: set[str] = set()
                # Provisional card uses the parser's first-call id ('call_0') so tool_start reconciles.
                _text_args_call_start = -1
                _text_args_streamed_upto = -1
                _text_args_id = ""
                _text_args_name = ""
                _confirm_gated_iteration = bool(confirm_tool_calls) and not bypass_permissions

                # Compact when the prompt eats the reply room, not only when it doesn't fit. Never refuses.
                if self._effective_context_length and conversation:
                    # Same remainder as preflight; whole-cap pricing compacts turns with room.
                    _reply_target = prompt_budget(
                        self._effective_context_length, _iteration_max_tokens
                    )
                    if (
                        estimate_messages_tokens_dense(self._countable_messages(conversation))
                        > 0.7 * _reply_target
                    ):
                        try:
                            _prompt_now = self.count_chat_tokens(
                                neutralize_control_markup_in_messages(
                                    self._countable_messages(conversation),
                                    _markup_cache,
                                    self.markup_profile,
                                ),
                                None,
                                safe_tools,
                                strict = True,
                                chat_template_kwargs = _reasoning_kw,
                            )
                        except Exception:
                            logger.debug("reply-room fit: prompt count failed", exc_info = True)
                            _prompt_now = None
                        if _prompt_now is not None and _prompt_now > _reply_target:
                            _roomy, _n_roomy = compact_newest_tool_arguments(
                                conversation,
                                protect_last = 1,
                                tokens_to_free = _prompt_now - _reply_target,
                                fits = lambda fitted: _fit_count_tokens(
                                    fitted, safe_tools, _reasoning_kw
                                )
                                <= _reply_target,
                            )
                            if _n_roomy:
                                _where = _compaction_change_note(
                                    conversation,
                                    _roomy,
                                    lambda prefix: _fit_count_tokens(
                                        prefix, safe_tools, _reasoning_kw
                                    ),
                                )
                                conversation[:] = _roomy
                                payload["messages"] = _sendable(conversation, _markup_cache)
                                logger.info(
                                    "Compacted %d completed tool call(s) for reply room: "
                                    "prompt was %d tokens against a %d-token budget%s",
                                    _n_roomy,
                                    _prompt_now,
                                    _reply_target,
                                    _where,
                                )
                _budget = self._window_thinking_budget(
                    conversation,
                    safe_tools,
                    _iteration_max_tokens,
                    thinking_budget_tokens,
                    enable_thinking,
                    payload.get("chat_template_kwargs"),
                    bool(payload.get("continue_final_message")),
                    cancel_event,
                )
                if _budget is not None:
                    payload["thinking_budget_tokens"] = _budget

                with self._open_chat_stream_with_respawn_retry(
                    payload,
                    cancel_event,
                    on_respawn = _refit_iteration_after_respawn,
                ) as (
                    response,
                    first_token_deadline,
                ):
                    for truncation in _respawn_truncations:
                        yield {"type": "context_truncated", **truncation}
                    raw_buf = ""
                    # A thoughts-only Marco round must not turn promotion off for later turns.
                    if not payload.get("continue_final_message"):
                        promote_reasoning_only = _caller_promote_reasoning_only
                    chunks = self._iter_tool_round_text(
                        response,
                        payload,
                        cancel_event,
                        first_token_deadline,
                        on_respawn = _refit_iteration_after_respawn,
                    )
                    if self._repair_marco_reasoning(payload):
                        chunks = repair_marco_reasoning_stream(chunks)
                    for raw_chunk in chunks:
                        raw_buf += raw_chunk
                        while "\n" in raw_buf:
                            line, raw_buf = raw_buf.split("\n", 1)
                            line = line.strip()

                            if not line:
                                continue
                            if (
                                line == "data: [DONE]"
                                and answer_stops is not None
                                and answer_stops.held
                            ):
                                raw_buf = (
                                    f"{_answer_stops_release(answer_stops)}\n{line}\n{raw_buf}"
                                )
                                continue
                            if line == "data: [DONE]":
                                if detect_state == _S_STREAMING and in_thinking:
                                    if has_content_tokens:
                                        cumulative_display += "</think>"
                                        _prov_entry = None
                                        if not _suppress_visible_output:
                                            yield {
                                                "type": "content",
                                                "text": _strip_tool_markup(
                                                    cumulative_display,
                                                    final = True,
                                                ),
                                            }
                                    else:
                                        cumulative_display = _finalize_reasoning_only_cumulative(
                                            cumulative_display,
                                            reasoning_accum,
                                            _iter_finish_reason,
                                            promote_reasoning_only,
                                            _resumed_reasoning,
                                        )
                                        _prov_entry = None
                                        if not _suppress_visible_output:
                                            yield {
                                                "type": "content",
                                                "text": cumulative_display,
                                            }
                                _stream_done = True
                                break  # exit inner while
                            if not line.startswith("data:"):
                                continue

                            try:
                                chunk_data = json.loads(line[5:])
                                if not isinstance(chunk_data, dict):
                                    continue
                                if chunk_data.get("type") == "marco_reasoning_only":
                                    promote_reasoning_only = False
                                if on_decode_slot is not None:
                                    slot = self.decode_slot_from_chunk(chunk_data)
                                    if slot is not None:
                                        on_decode_slot(self.base_url, slot)

                                _report_live_llama_timings(perf_callback, chunk_data)
                                _ct = chunk_data.get("timings")
                                if _ct:
                                    _iter_timings = _ct
                                _cu = chunk_data.get("usage")
                                if _cu:
                                    _iter_usage = _cu
                                if "__verbose" in chunk_data:
                                    _stop_sequence = stopping_word_from_chunk(chunk_data)

                                # Error chunks have no choices; don't drop them.
                                _stream_error = stream_error_from_chunk(chunk_data)
                                if _stream_error is not None:
                                    # A rejected later call (`;`-joined) must not lose the complete ones before it.
                                    if (
                                        has_structured_tc
                                        and is_tool_parse_rejection(chunk_data)
                                        and _structured_calls_complete(tool_calls_acc)
                                    ):
                                        logger.info(
                                            "llama-server rejected a later tool call; "
                                            "running the %d complete one(s) before it",
                                            len(tool_calls_acc),
                                        )
                                        _stream_done = True
                                        break
                                    raise _stream_error
                                choices = chunk_data.get("choices", [])
                                if not choices:
                                    continue

                                delta = choices[0].get("delta", {})
                                _fr = choices[0].get("finish_reason")
                                if _fr:
                                    _iter_finish_reason = _fr

                                # ── Structured tool_calls ──
                                tc_deltas = delta.get("tool_calls")
                                if tc_deltas and answer_stops is not None and answer_stops.held:
                                    # Held text goes out before the call, where the model wrote it.
                                    raw_buf = (
                                        f"{_answer_stops_release(answer_stops)}\n{line}\n{raw_buf}"
                                    )
                                    continue
                                if tc_deltas:
                                    # Keep visible preface before draining the structured call.
                                    has_structured_tc = True
                                    detect_state = _S_DRAINING
                                    # Close reasoning before the card, as in the is_match path.
                                    if _close_streamed_think():
                                        yield {"type": "content", "text": cumulative_display}
                                    for tc_d in tc_deltas:
                                        idx = tc_d.get("index", 0)
                                        tc_id = tc_d.get("id")
                                        # a second call at a reused index forks its own slot; bare fragments follow whichever call owns the index now
                                        acc_key = tool_calls_open_key.get(idx, idx)
                                        if isinstance(tc_id, str) and tc_id:
                                            open_id = tool_calls_acc.get(acc_key, {}).get("id")
                                            # a synthetic placeholder is not a rival call, so a first real id still lands on the slot that is open
                                            if (
                                                open_id
                                                and acc_key not in tool_calls_synthetic_ids
                                                and open_id != tc_id
                                            ):
                                                first_id = tool_calls_acc.get(idx, {}).get("id")
                                                acc_key = idx if first_id == tc_id else (idx, tc_id)
                                        tool_calls_open_key[idx] = acc_key
                                        if acc_key not in tool_calls_acc:
                                            tool_calls_acc[acc_key] = {
                                                "id": tc_id or f"call_{idx}",
                                                "type": "function",
                                                "function": {
                                                    "name": "",
                                                    "arguments": "",
                                                },
                                            }
                                            if not tc_id:
                                                tool_calls_synthetic_ids.add(acc_key)
                                        elif tc_id:
                                            # Display only, accumulator untouched: first tool_args event sends the backlog, later ones fragments.
                                            tool_calls_acc[acc_key]["id"] = tc_id
                                            tool_calls_synthetic_ids.discard(acc_key)
                                        func = tc_d.get("function", {})
                                        if func.get("name"):
                                            tool_calls_acc[acc_key]["function"]["name"] += func[
                                                "name"
                                            ]
                                        if func.get("arguments"):
                                            tool_calls_acc[acc_key]["function"]["arguments"] += (
                                                func["arguments"]
                                            )
                                        current_name = tool_calls_acc[acc_key]["function"].get(
                                            "name", ""
                                        )
                                        fallback_id = f"call_{idx}"
                                        current_id = tool_calls_acc[acc_key].get("id", fallback_id)
                                        is_first_accumulated_call = (
                                            next(iter(tool_calls_acc)) == acc_key
                                        )
                                        already_started = (
                                            current_id in provisional_started_tool_calls
                                        )
                                        # Empty/synthetic ids cannot reconcile with real starts.
                                        has_real_id = bool(current_id) and current_id != fallback_id
                                        _is_completed_one_shot = (
                                            current_name == "render_html"
                                            and _tool_succeeded("render_html")
                                        )
                                        # render_html is one-shot.
                                        _one_shot_already_provisional = (
                                            current_name == "render_html"
                                            and "render_html"
                                            in provisional_started_tool_calls.values()
                                        )
                                        # Later parallel cards reconcile only when parallel use is on; early cards follow the prompt rule, not the raw confirm flag, so always-safe tools stream.
                                        _confirm_gated = (
                                            tool_call_may_prompt(
                                                confirm_tool_calls = bool(confirm_tool_calls),
                                                bypass_permissions = bypass_permissions,
                                                permission_mode = permission_mode,
                                                name = current_name,
                                                sandbox_level = sandbox_level,
                                                session_id = session_id,
                                            )
                                            # Gated text previews stream; hiding blanks chat.
                                            and not has_text_only_provisional_card(current_name)
                                        )
                                        _args_len = len(
                                            tool_calls_acc[acc_key]["function"].get("arguments", "")
                                        )
                                        _payload_is_large = (
                                            current_name == "render_html"
                                            or _args_len >= _PROVISIONAL_ARGS_MIN_CHARS
                                        )
                                        if (
                                            current_name
                                            and (
                                                is_first_accumulated_call
                                                or not disable_parallel_tool_use
                                            )
                                            and has_real_id
                                            and not already_started
                                            and not _is_completed_one_shot
                                            and not _one_shot_already_provisional
                                            and not _confirm_gated
                                            and _payload_is_large
                                            and any(
                                                (tool.get("function") or {}).get("name")
                                                == current_name
                                                for tool in safe_tools
                                            )
                                        ):
                                            provisional_started_tool_calls[current_id] = (
                                                current_name
                                            )
                                            yield {
                                                "type": "tool_start",
                                                "tool_name": current_name,
                                                "tool_call_id": current_id,
                                                "arguments": {},
                                                "provenance": provisional_tool_provenance(
                                                    current_name
                                                ),
                                            }
                                        # Stream argument text so the UI shows code being written:
                                        # backlog first, then fragments; accumulator untouched.
                                        if current_id in provisional_started_tool_calls:
                                            if current_id not in arg_streamed_tool_call_ids:
                                                arg_streamed_tool_call_ids.add(current_id)
                                                _args_backlog = tool_calls_acc[acc_key][
                                                    "function"
                                                ].get("arguments", "")
                                                if _args_backlog:
                                                    yield {
                                                        "type": "tool_args",
                                                        "tool_call_id": current_id,
                                                        "tool_name": current_name,
                                                        "text": _args_backlog,
                                                    }
                                            elif func.get("arguments"):
                                                yield {
                                                    "type": "tool_args",
                                                    "tool_call_id": current_id,
                                                    "tool_name": current_name,
                                                    "text": func["arguments"],
                                                }
                                    continue

                                # ── Reasoning tokens ──
                                # Reasoning streams live except while DRAINING: it is orthogonal to tool detection, and the route resets prev_text on tool_start so think stays a monotonic prefix.
                                reasoning = delta.get("reasoning_content", "")
                                if reasoning:
                                    if _reasoning_started_at is None:
                                        _reasoning_started_at = time.monotonic()
                                    reasoning_accum += reasoning
                                    _loop_reasoning.append(reasoning)
                                    if detect_state != _S_DRAINING:
                                        if not in_thinking:
                                            # A suppressed pass's wraps are recorded only if the pass is released.
                                            if (
                                                reasoning_provenance is not None
                                                and _suppress_visible_output
                                            ):
                                                _prov_entry = {"len": 0}
                                                if cumulative_display:
                                                    _prov_entry["at"] = len(cumulative_display)
                                                _withheld_wraps.append(_prov_entry)
                                            elif (
                                                reasoning_provenance is not None
                                                and not cumulative_display
                                            ):
                                                reasoning_provenance["wrapped"] = (
                                                    reasoning_provenance.get("wrapped", 0) + 1
                                                )
                                                _prov_entry = _lead_wrap = {"len": 0}
                                                reasoning_provenance.setdefault("wraps", []).append(
                                                    _prov_entry
                                                )
                                            elif reasoning_provenance is not None:
                                                _prov_entry = {
                                                    "len": 0,
                                                    "at": len(cumulative_display),
                                                }
                                                reasoning_provenance.setdefault("later", []).append(
                                                    _prov_entry
                                                )
                                            cumulative_display += "<think>"
                                            in_thinking = True
                                        cumulative_display += reasoning
                                        if _prov_entry is not None:
                                            _prov_entry["len"] += len(reasoning)
                                        if not _suppress_visible_output:
                                            yield {
                                                "type": "content",
                                                "text": cumulative_display,
                                            }

                                # ── Content tokens ──
                                token = delta.get("content", "")
                                if (
                                    token
                                    and answer_stops is not None
                                    and not chunk_data.get(_ANSWER_STOPS_RELEASED)
                                ):
                                    token = answer_stops.feed(token)
                                    if answer_stops.hit is not None:
                                        _iter_finish_reason = "stop"
                                        _stop_sequence = answer_stops.hit
                                        _iter_usage = usage_at_answer_stop(
                                            _iter_usage, _iter_timings
                                        )
                                        raw_buf = "data: [DONE]\n"
                                if token:
                                    if (
                                        _reasoning_started_at is not None
                                        and not _reasoning_summary_emitted
                                    ):
                                        _reasoning_summary_emitted = True
                                        _summary = _reasoning_summary_event(_reasoning_started_at)
                                        if _suppress_visible_output:
                                            _deferred_reasoning_summary = _summary
                                        else:
                                            yield _summary
                                    has_content_tokens = True
                                    content_accum += token

                                    if detect_state == _S_DRAINING:
                                        # Provisional card for TEXT call, gated on name+size.
                                        if not has_structured_tc and _text_args_call_start >= 0:
                                            if not _text_args_id:
                                                _call_text = content_accum[_text_args_call_start:]
                                                _sniffed = _sniff_text_tool_name(
                                                    _call_text, _enabled_tool_names
                                                )
                                                # Structured-path rule: gated calls
                                                # stream only from a text-preview card.
                                                if (
                                                    _sniffed
                                                    and not (
                                                        _confirm_gated_iteration
                                                        and (
                                                            permission_mode != "off"
                                                            or tool_call_may_prompt(
                                                                confirm_tool_calls = True,
                                                                bypass_permissions = False,
                                                                permission_mode = "off",
                                                                name = _sniffed,
                                                                sandbox_level = sandbox_level,
                                                                session_id = session_id,
                                                            )
                                                        )
                                                        and not has_text_only_provisional_card(
                                                            _sniffed
                                                        )
                                                    )
                                                    and (
                                                        _sniffed == "render_html"
                                                        or len(_call_text)
                                                        >= _PROVISIONAL_ARGS_MIN_CHARS
                                                    )
                                                ):
                                                    _text_args_id = "call_0"
                                                    _text_args_name = _sniffed
                                                    if (
                                                        _text_args_id
                                                        not in provisional_started_tool_calls
                                                    ):
                                                        provisional_started_tool_calls[
                                                            _text_args_id
                                                        ] = _sniffed
                                                        yield {
                                                            "type": "tool_start",
                                                            "tool_name": _sniffed,
                                                            "tool_call_id": _text_args_id,
                                                            "arguments": {},
                                                            "provenance": provisional_tool_provenance(
                                                                _sniffed
                                                            ),
                                                        }
                                                    yield {
                                                        "type": "tool_args",
                                                        "tool_call_id": _text_args_id,
                                                        "tool_name": _sniffed,
                                                        "text": _call_text,
                                                    }
                                                    _text_args_streamed_upto = len(content_accum)
                                            elif len(content_accum) > _text_args_streamed_upto:
                                                yield {
                                                    "type": "tool_args",
                                                    "tool_call_id": _text_args_id,
                                                    "tool_name": _text_args_name,
                                                    "text": content_accum[
                                                        _text_args_streamed_upto:
                                                    ],
                                                }
                                                _text_args_streamed_upto = len(content_accum)

                                    elif detect_state == _S_STREAMING:
                                        if in_thinking:
                                            cumulative_display += "</think>"
                                            in_thinking = False
                                            _prov_entry = None
                                        cumulative_display += token
                                        cleaned = _strip_tool_markup_streaming(cumulative_display)
                                        # Hold a trailing bare tool name (split rehearsal) until [ARGS] arrives; later prose or stream end releases it.
                                        _hold = _held_rehearsal_tail_len(cleaned, _detect_tools)
                                        _emit = (
                                            cleaned[: len(cleaned) - _hold] if _hold else cleaned
                                        )
                                        if len(_emit) > len(_last_emitted):
                                            _last_emitted = _emit
                                            if not _suppress_visible_output:
                                                yield {
                                                    "type": "content",
                                                    "text": _emit,
                                                }

                                    elif detect_state == _S_BUFFERING:
                                        content_buffer += token
                                        stripped_buf = content_buffer.lstrip()
                                        if not stripped_buf:
                                            continue

                                        # Bracket tags arrive mid-buffer, so substring-check too;
                                        # ``[ARGS]`` counts only as a regex-matched NAME[ARGS].
                                        is_prefix = False
                                        is_match = False
                                        for sig in _tool_xml_signals:
                                            if stripped_buf.startswith(sig):
                                                is_match = True
                                                break
                                            if sig.startswith(stripped_buf):
                                                is_prefix = True
                                                break
                                            if sig == "[ARGS]":
                                                # Only active NAME[ARGS] counts; inactive-name prose is gated out, not drained/parsed
                                                if (
                                                    _gguf_rehearsal_signal_pos(
                                                        stripped_buf, _detect_tools
                                                    )
                                                    >= 0
                                                ):
                                                    is_match = True
                                                    break
                                            elif sig.startswith("[") and sig in stripped_buf:
                                                is_match = True
                                                break

                                        # Split rehearsal: hold the bare name until its [ARGS] arrives and matches above.
                                        is_rehearsal_prefix = False
                                        if (
                                            not is_match
                                            and not is_prefix
                                            and _is_rehearsal_prefix(stripped_buf, _detect_tools)
                                        ):
                                            is_prefix = True
                                            is_rehearsal_prefix = True

                                        # Signal-less call shapes: Llama-3.2 bare JSON and Gemma call:NAME{...}.
                                        _hold_buffer = False
                                        _drain_silently = False
                                        if not is_match and not is_prefix:
                                            _bare = strip_llama3_leading_sentinels(stripped_buf)
                                            if _bare.startswith("{"):
                                                if _balanced_brace_end(_bare, 0) is None:
                                                    if len(stripped_buf) < _MAX_BARE_JSON_BUFFER:
                                                        _hold_buffer = True
                                                    elif _looks_like_enabled_bare_json(
                                                        _bare, _enabled_tool_names
                                                    ):
                                                        # Oversized, still-open enabled call: drain, don't leak; a giant ordinary JSON answer still streams.
                                                        _drain_silently = True
                                                elif self._parse_tool_calls_from_text(
                                                    content_buffer,
                                                    allow_incomplete = auto_heal_tool_calls,
                                                    enabled_tool_names = _enabled_tool_names,
                                                ):
                                                    _drain_silently = True
                                                elif blocked_bare_json_chain_may_continue(
                                                    content_buffer, _enabled_tool_names
                                                ):
                                                    if len(stripped_buf) < _MAX_BARE_JSON_BUFFER:
                                                        _hold_buffer = True
                                                    else:
                                                        # Fail closed on peer-executable text.
                                                        _drain_silently = True
                                            elif (
                                                "call:".startswith(stripped_buf)
                                                or _GEMMA_BARE_TC_PREFIX_RE.match(stripped_buf)
                                                is not None
                                                or _gemma_lead_promotable(stripped_buf)
                                                or blocked_gemma_chain_may_continue(
                                                    stripped_buf, _enabled_tool_names
                                                )
                                            ):
                                                # Whitespace-tolerant like the parser; a name this gate rejects streams as prose.
                                                if _gemma_lead_promotable(stripped_buf):
                                                    _drain_silently = True
                                                elif blocked_gemma_chain_may_continue(
                                                    stripped_buf, _enabled_tool_names
                                                ):
                                                    # A promotable peer behind a blocked call must not
                                                    # stream first.
                                                    if self._parse_tool_calls_from_text(
                                                        content_buffer,
                                                        allow_incomplete = auto_heal_tool_calls,
                                                        enabled_tool_names = _enabled_tool_names,
                                                    ):
                                                        _drain_silently = True
                                                    elif len(stripped_buf) < _MAX_BARE_JSON_BUFFER:
                                                        _hold_buffer = True
                                                    else:
                                                        _drain_silently = True
                                                elif len(stripped_buf) < _MAX_BUFFER_CHARS:
                                                    _hold_buffer = True

                                        if _drain_silently:
                                            # The buffered content IS the call, drained unyielded; a live <think> prefix is separate: close it.
                                            detect_state = _S_DRAINING
                                            # Call text begins at the held buffer (live arg display only; UI extracts the code).
                                            _text_args_call_start = len(content_accum) - len(
                                                content_buffer
                                            )
                                            if _close_streamed_think():
                                                yield {
                                                    "type": "content",
                                                    "text": cumulative_display,
                                                }
                                        elif is_match:
                                            # Flush visible prefix before DRAINING so the route sends it before tool_start; use the final strip, a streaming one would leak markup.
                                            _flush_reasoning_and_buffer()
                                            cleaned = _strip_tool_markup(
                                                cumulative_display,
                                                final = True,
                                                force = True,
                                            )
                                            if len(cleaned) > len(_last_emitted):
                                                _last_emitted = cleaned
                                                if not _suppress_visible_output:
                                                    yield {
                                                        "type": "content",
                                                        "text": cleaned,
                                                    }
                                            detect_state = _S_DRAINING
                                            # Live-arg display starts at the held buffer (visible prefix flushed above; UI extracts the code).
                                            _text_args_call_start = len(content_accum) - len(
                                                content_buffer
                                            )
                                        elif _hold_buffer or (
                                            is_prefix
                                            and (
                                                is_rehearsal_prefix
                                                or len(stripped_buf) < _MAX_BUFFER_CHARS
                                            )
                                        ):
                                            # Rehearsal is self-bounded; cap spares MCP names.
                                            pass  # keep buffering
                                        else:
                                            detect_state = _S_STREAMING
                                            _flush_reasoning_and_buffer()
                                            cleaned = _strip_tool_markup(
                                                cumulative_display,
                                            )
                                            _hold = _held_rehearsal_tail_len(cleaned, _detect_tools)
                                            _emit = (
                                                cleaned[: len(cleaned) - _hold]
                                                if _hold
                                                else cleaned
                                            )
                                            if len(_emit) > len(_last_emitted):
                                                _last_emitted = _emit
                                                if not _suppress_visible_output:
                                                    yield {
                                                        "type": "content",
                                                        "text": _emit,
                                                    }

                            except json.JSONDecodeError:
                                logger.debug(f"Skipping malformed SSE line: {line[:100]}")
                        if _stream_done:
                            break  # exit outer for

                # ── Resolve BUFFERING at stream end ──
                if detect_state == _S_BUFFERING:
                    stripped_buf = content_buffer.lstrip()
                    # Bare JSON has no XML signal; route to DRAINING or it is flushed raw.
                    _bare_eos = strip_llama3_leading_sentinels(stripped_buf)
                    # Gate on enabled names so an ordinary JSON answer isn't routed to DRAINING and dropped.
                    _is_bare_tc = bool(active_tools) and _looks_like_enabled_bare_json(
                        _bare_eos, _enabled_tool_names
                    )
                    if stripped_buf and _gguf_has_genuine_tool_signal(
                        stripped_buf, _tool_xml_signals, _detect_tools
                    ):
                        detect_state = _S_DRAINING
                    elif _is_bare_tc:
                        detect_state = _S_DRAINING
                    elif content_accum or reasoning_accum:
                        detect_state = _S_STREAMING
                        if content_buffer:
                            _flush_reasoning_and_buffer()
                            if not _suppress_visible_output:
                                yield {
                                    "type": "content",
                                    "text": _strip_tool_markup(
                                        cumulative_display,
                                        final = True,
                                    ),
                                }
                        elif reasoning_accum and not has_content_tokens:
                            # Reasoning-only reply: show as main response, like the no-tool path.
                            if _reasoning_started_at is not None and not _reasoning_summary_emitted:
                                _reasoning_summary_emitted = True
                                _summary = _reasoning_summary_event(_reasoning_started_at)
                                if _suppress_visible_output:
                                    _deferred_reasoning_summary = _summary
                                else:
                                    yield _summary
                            cumulative_display = _finalize_reasoning_only_cumulative(
                                cumulative_display,
                                reasoning_accum,
                                _iter_finish_reason,
                                promote_reasoning_only,
                                _resumed_reasoning,
                            )
                            _prov_entry = None
                            if not _suppress_visible_output:
                                yield {
                                    "type": "content",
                                    "text": cumulative_display,
                                }
                    else:
                        # A leading `{` is an ordinary JSON answer; other partial markup is dropped.
                        _held = strip_llama3_leading_sentinels(content_buffer.lstrip())
                        if _held.startswith("{") and not _suppress_visible_output:
                            yield {"type": "content", "text": _held}
                        return

                # ── STREAMING path: no tool call ──
                if detect_state == _S_STREAMING:
                    # Safety net: re-parse unconditionally; bare-JSON and Gemma calls have no XML signal.
                    _safety_tc = self._parse_tool_calls_from_text(
                        content_accum,
                        allow_incomplete = auto_heal_tool_calls,
                        enabled_tool_names = _enabled_tool_names,
                    )
                    if not _safety_tc:
                        # ── Re-prompt on plan-without-action ──
                        # Classify only what the user sees.
                        _visible_raw = content_accum.strip()
                        _visible = (
                            _strip_tool_markup(content_accum, final = True).strip()
                            if _visible_raw
                            else ""
                        )
                        _reasoning = reasoning_accum.strip()
                        # Magistral-style bracketed reasoning is stripped whole; fall back to raw.
                        _stripped = _visible or _reasoning or _visible_raw
                        # Thinking rendered as <think> in CONTENT stays in _visible; a fence inside one was never shown.
                        _visible_answer = _text_outside_think(_visible).strip()
                        # On the Anthropic path reasoning stays a thinking block, unseen.
                        _reasoning_shown = (
                            not has_content_tokens
                            and promote_reasoning_only
                            and _iter_finish_reason != "length"
                        )
                        _artifact_text = (
                            _visible_answer
                            if _visible_answer
                            else (_reasoning if _reasoning_shown else "")
                        )
                        # A plan only thought is not announced; _stripped stays whole, replayed and compared for repeats.
                        _intent_text = _visible_answer if _visible_answer else _stripped

                        # ── Continue an answer the window cut in half ──
                        # Answer cut by the window: continue it via continue_final_message so it
                        # resumes mid-token.
                        _partial_answer = content_accum.strip()
                        if (
                            _iter_finish_reason == "length"
                            and _partial_answer
                            and not tool_calls_acc
                            and _length_continuations < _MAX_LENGTH_CONTINUATIONS
                        ):
                            # Refuse to continue repetitive output, or the echo is stitched into the answer.
                            if is_repetition_dominated(_partial_answer):
                                logger.info(
                                    "Truncated answer is repetition-dominated (%d chars); "
                                    "keeping it as-is rather than continuing an echo",
                                    len(_partial_answer),
                                )
                            else:
                                _length_continuations += 1
                                logger.info(
                                    "Answer cut off at %d chars; continuing %d/%d",
                                    len(_partial_answer),
                                    _length_continuations,
                                    _MAX_LENGTH_CONTINUATIONS,
                                )
                                # Candidate first: an unservable retry must not spend conversation or usage.
                                _cand_c = list(conversation)
                                append_assistant_turn(
                                    _cand_c,
                                    # Unstripped, so the replayed prefix matches the streamed text exactly.
                                    {"role": "assistant", "content": content_accum},
                                    continue_final_message = True,
                                )
                                _fu_c = (
                                    _backfill_usage_from_timings(_iter_usage, _iter_timings) or {}
                                )
                                # A `length` stop spent the whole allowance; charge that when usage is missing.
                                _spent_c = _fu_c.get("completion_tokens", 0) or int(
                                    payload.get("max_tokens") or 0
                                )
                                _cap_left_c = _loop_budget_left(_spent_c)
                                _fits_c = _cap_left_c != 0 and _loop_continuation_fits(
                                    _cand_c, safe_tools, _reasoning_kw, True
                                )
                                if _cap_left_c != 0 and not _fits_c:
                                    # Like the thought continuation: abandoning ends the turn, so preflight never drops older exchanges.
                                    _evicted_c = _evict_until_it_fits(
                                        _cand_c, safe_tools, _reasoning_kw, True
                                    )
                                    if _evicted_c is not None and _loop_continuation_fits(
                                        _evicted_c, safe_tools, _reasoning_kw, True
                                    ):
                                        _cand_c = _evicted_c
                                        _fits_c = True
                                if _cap_left_c == 0 or not _fits_c:
                                    logger.info(
                                        "Not continuing the answer: %s",
                                        "the caller's output cap is spent"
                                        if _cap_left_c == 0
                                        else "the retry prompt would not be served",
                                    )
                                    _length_continuations -= 1
                                else:
                                    conversation[:] = _cand_c
                                    continue_final_message = True
                                    if _cap_left_c is not None:
                                        _continuation_max_tokens = _cap_left_c
                                    _accumulated_completion_tokens += _fu_c.get(
                                        "completion_tokens", 0
                                    )
                                    _it_c = _iter_timings or {}
                                    _accumulated_predicted_ms += _it_c.get("predicted_ms", 0)
                                    _accumulated_predicted_n += _it_c.get("predicted_n", 0)
                                    if _continuation_credits < _MAX_CONTINUATION_CREDITS:
                                        _continuation_credits += 1
                                    yield {"type": "status", "text": ""}
                                    yield {
                                        "type": "status",
                                        "text": _CONTINUE_TRUNCATED_ANSWER_STATUS,
                                    }
                                    continue

                        # ── Continue a turn that ended inside its own thought ──
                        # Ahead of the re-prompt, which only handles SHORT responses.
                        if (
                            _iter_finish_reason == "length"
                            and not content_accum.strip()
                            and reasoning_accum.strip()
                            and _length_continuations < _MAX_LENGTH_CONTINUATIONS
                        ):
                            _length_continuations += 1
                            # Thinking off, or the retry fails the same way.
                            _effective_enable_thinking = False
                            _effective_reasoning_effort = None
                            logger.info(
                                "Turn ended inside its reasoning (%d chars, finish_reason "
                                "length); continuing %d/%d with thinking off",
                                len(reasoning_accum),
                                _length_continuations,
                                _MAX_LENGTH_CONTINUATIONS,
                            )
                            # Check fit and cap: the recovery request must not be rejected.
                            _cand_l = list(conversation)
                            append_assistant_turn(
                                _cand_l,
                                {
                                    "role": "assistant",
                                    # The stream holds only the resumed thought's tail.
                                    "content": _unfinished_thought_progress(
                                        _resumed_reasoning + reasoning_accum
                                    ),
                                },
                                continue_final_message = continue_final_message,
                            )
                            if _resumed_reasoning:
                                _cand_l[-1].pop("reasoning_content", None)
                            _cand_l.append(
                                {
                                    "role": "user",
                                    "content": _continue_after_length_message(),
                                }
                            )
                            _fu_l = _backfill_usage_from_timings(_iter_usage, _iter_timings) or {}
                            _spent_l = _fu_l.get("completion_tokens", 0) or int(
                                payload.get("max_tokens") or 0
                            )
                            _cap_left_l = _loop_budget_left(_spent_l)
                            # Recompute kwargs with thinking off so admission prices the real request.
                            _off_kw_l = _with_template_extras(
                                self._request_reasoning_kwargs(False, None, preserve_thinking),
                                chat_template_kwargs,
                            )
                            # Counted ONCE normally: eviction below runs only on a candidate already found too large.
                            _fits_l = _cap_left_l != 0 and _loop_continuation_fits(
                                _cand_l, safe_tools, _off_kw_l
                            )
                            if _cap_left_l != 0 and not _fits_l:
                                # Try eviction: refusing here ends the turn.
                                _evicted_l = _evict_until_it_fits(_cand_l, safe_tools, _off_kw_l)
                                if _evicted_l is not None and _loop_continuation_fits(
                                    _evicted_l, safe_tools, _off_kw_l
                                ):
                                    _cand_l = _evicted_l
                                    _fits_l = True
                            if _cap_left_l == 0 or not _fits_l:
                                logger.info(
                                    "Not continuing the thought: %s",
                                    "the caller's output cap is spent"
                                    if _cap_left_l == 0
                                    else "the retry prompt would not be served",
                                )
                                _reasoning_cap_spent = _cap_left_l == 0
                                _length_continuations -= 1
                                _effective_enable_thinking = enable_thinking
                                _effective_reasoning_effort = reasoning_effort
                            else:
                                conversation[:] = _cand_l
                                _thought_before_retries = _join_thoughts(
                                    _thought_before_retries, _resumed_reasoning + reasoning_accum
                                )
                                if _cap_left_l is not None:
                                    _continuation_max_tokens = _cap_left_l
                                _accumulated_completion_tokens += _fu_l.get("completion_tokens", 0)
                                _it_l = _iter_timings or {}
                                _accumulated_predicted_ms += _it_l.get("predicted_ms", 0)
                                _accumulated_predicted_n += _it_l.get("predicted_n", 0)
                                # Blank status first so the route resets its text cursor.
                                if _continuation_credits < _MAX_CONTINUATION_CREDITS:
                                    _continuation_credits += 1
                                yield {"type": "status", "text": ""}
                                yield {"type": "status", "text": _CONTINUE_AFTER_LENGTH_STATUS}
                                continue

                        if (
                            _iter_finish_reason == "length"
                            and not content_accum.strip()
                            and reasoning_accum.strip()
                        ):
                            # Allowance spent: say so rather than return an empty message.
                            logger.info(
                                "Reasoning exhausted the window %d times; giving up with "
                                "an explanation",
                                _length_continuations,
                            )
                            # Re-read the cap: the last attempt may have exhausted Max Tokens.
                            _fu_g = _backfill_usage_from_timings(_iter_usage, _iter_timings) or {}
                            _spent_g = _fu_g.get("completion_tokens", 0) or int(
                                payload.get("max_tokens") or 0
                            )
                            _cap_spent_g = _reasoning_cap_spent or _loop_budget_left(_spent_g) == 0
                            yield {"type": "status", "text": ""}
                            if not (
                                record_cut_thought
                                and not _cap_spent_g
                                and self._mark_cut_thought(
                                    thread_id,
                                    _join_thoughts(
                                        _thought_before_retries,
                                        _resumed_reasoning + reasoning_accum,
                                    ),
                                )
                            ):
                                yield {
                                    "type": "content",
                                    "text": (
                                        _reasoning_cap_spent_message(max_tokens)
                                        if _cap_spent_g
                                        else _thinking_exhausted_message(
                                            self._effective_context_length
                                        )
                                    ),
                                }
                            _meta = _build_metadata_event(
                                _iter_usage, _iter_timings, _iter_finish_reason
                            )
                            if _meta is not None:
                                yield _meta
                            return

                        _render_html_already_done_intent = _tool_succeeded(
                            "render_html"
                        ) and re.search(
                            r"(?i)\brender[_\s-]?html\b",
                            _stripped,
                        )
                        # Post-tool stall gets one nudge (retries re-run tools). _auto counts RAG autoinject.
                        _already_acted = bool(_auto) or any(
                            record.executed for record in tool_controller.history
                        )
                        if _already_acted:
                            _reprompt_used, _reprompt_cap = _post_tool_reprompts, 1
                        else:
                            _reprompt_used, _reprompt_cap = _reprompt_count, _MAX_REPROMPTS
                        # None follows the shared process default; explicit values win.
                        if (
                            auto_heal_tool_calls
                            and _nudge_enabled(nudge_tool_calls)
                            and active_tools
                            and not _render_html_already_done_intent
                            # Telling the user what only they can do is the answer, not a stall.
                            and not tool_controller.awaiting_user
                            and _reprompt_used < _reprompt_cap
                            and not _is_reprompt_repeat(_stripped, _last_reprompt_text)
                            # _stripped is what gets replayed; intent text may be a short tail.
                            and len(_stripped) < _REPROMPT_MAX_CHARS
                            # Promoted reasoning is a display fallback; the model did not ask the user.
                            and _is_short_intent_without_action(
                                _intent_text, shown = bool(_visible_answer)
                            )
                            and not (_artifact_text and _has_answer_artifact(_artifact_text))
                        ):
                            _reprompt_count += 1
                            if _already_acted:
                                _post_tool_reprompts += 1
                            _last_reprompt_text = _stripped
                            logger.info(
                                f"Re-prompt {_reprompt_used + 1}/{_reprompt_cap}: "
                                f"model responded without calling tools "
                                f"({len(_stripped)} chars)"
                            )
                            # Merge into a resumed partial to keep role alternation.
                            append_assistant_turn(
                                conversation,
                                {"role": "assistant", "content": _stripped},
                                continue_final_message = continue_final_message,
                            )
                            available_tool_names = [
                                (tool.get("function") or {}).get("name")
                                for tool in active_tools
                                if isinstance(tool, dict) and isinstance(tool.get("function"), dict)
                            ]
                            available_tool_names = [name for name in available_tool_names if name]
                            tool_hint = " or ".join(available_tool_names) or "an available tool"
                            _forced_tool_call_pending = True
                            conversation.append(
                                {
                                    "role": "user",
                                    "content": _reprompt_to_act_message(tool_hint),
                                }
                            )
                            _fu_r = _backfill_usage_from_timings(_iter_usage, _iter_timings) or {}
                            _accumulated_completion_tokens += _fu_r.get("completion_tokens", 0)
                            _it_r = _iter_timings or {}
                            _accumulated_predicted_ms += _it_r.get("predicted_ms", 0)
                            _accumulated_predicted_n += _it_r.get("predicted_n", 0)
                            # Blank first (the route resets its cursor only on empty status).
                            yield {"type": "status", "text": ""}
                            yield {"type": "status", "text": _NUDGE_TOOL_CALLS_STATUS}
                            continue

                        if _forced_tool_call_pending:
                            _forced_tool_call_pending = False
                            if not _should_suppress_forced_no_tool_output(
                                _stripped,
                                _last_reprompt_text,
                            ):
                                for _wrap in _withheld_wraps:
                                    if "at" in _wrap:
                                        reasoning_provenance.setdefault("later", []).append(_wrap)
                                        continue
                                    reasoning_provenance["wrapped"] = (
                                        reasoning_provenance.get("wrapped", 0) + 1
                                    )
                                    reasoning_provenance.setdefault("wraps", []).append(_wrap)
                                    _lead_wrap = _wrap
                                if cumulative_display:
                                    forced_visible_text = _strip_tool_markup(
                                        cumulative_display,
                                        final = True,
                                    )
                                elif content_accum:
                                    forced_visible_text = _strip_tool_markup(
                                        content_accum,
                                        final = True,
                                    )
                                else:
                                    forced_visible_text = reasoning_accum
                                if forced_visible_text:
                                    yield {
                                        "type": "content",
                                        "text": forced_visible_text,
                                    }
                                    if _deferred_reasoning_summary is not None:
                                        yield _deferred_reasoning_summary
                        elif not _suppress_visible_output:
                            # Plain answer with no [ARGS] following: the held rehearsal tail is real prose, so release it.
                            _final_clean = _strip_tool_markup_streaming(cumulative_display)
                            if len(_final_clean) > len(_last_emitted):
                                yield {"type": "content", "text": _final_clean}

                        # Content was already streamed.  Yield metadata.
                        yield {"type": "status", "text": ""}
                        _cut = _quote_cut_event(
                            reasoning_accum,
                            _visible,
                            _iter_finish_reason,
                            promote_reasoning_only,
                        )
                        if _cut is not None:
                            yield _cut
                        _meta = _build_metadata_event(
                            _iter_usage, _iter_timings, _iter_finish_reason
                        )
                        if _meta is not None:
                            yield _meta
                        return

                    # Safety net caught tool XML -- treat as tool call.
                    tool_calls = _safety_tc
                    content_text = _strip_tool_markup(
                        content_accum,
                        final = True,
                        force = True,
                    )
                    logger.info(
                        f"Safety net: parsed {len(tool_calls)} tool call(s) from streamed content"
                    )
                else:
                    # ── DRAINING path: assemble tool_calls ──
                    tool_calls = None
                    content_text = content_accum
                    if has_structured_tc:
                        # Drop incomplete fragments. First-seen order so forked calls run last.
                        tool_calls = [
                            call
                            for call in tool_calls_acc.values()
                            if (call.get("function", {}).get("name", "").strip())
                        ] or None
                    if not tool_calls:
                        # Unconditional: bare-JSON / Gemma calls carry no XML signal.
                        tool_calls = self._parse_tool_calls_from_text(
                            content_accum,
                            allow_incomplete = auto_heal_tool_calls,
                            enabled_tool_names = _enabled_tool_names,
                        )
                    if tool_calls and not has_structured_tc:
                        content_text = _strip_tool_markup(
                            content_text,
                            final = True,
                            force = True,
                        )
                        # Also drop a leading bare-JSON call so it isn't replayed as text.
                        content_text = strip_leading_bare_json_call(
                            content_text, _enabled_tool_names
                        )
                    if tool_calls:
                        logger.info(
                            f"Parsed {len(tool_calls)} tool call(s) from "
                            f"{'structured delta' if has_structured_tc else 'content text'}"
                        )
                    if not tool_calls:
                        # False positive: close provisional cards or they spin forever.
                        for _pid, _pname in provisional_started_tool_calls.items():
                            if _pid not in resolved_provisional_tool_call_ids:
                                resolved_provisional_tool_call_ids.add(_pid)
                                yield {
                                    "type": "tool_end",
                                    "tool_name": _pname,
                                    "tool_call_id": _pid,
                                    "result": "",
                                    "provenance": provisional_tool_provenance(_pname),
                                }
                        # Merge metrics from prior tool iterations so they aren't dropped.
                        yield {"type": "status", "text": ""}
                        if content_accum:
                            content_accum = _strip_tool_markup(content_accum, final = True)
                        # With Auto-Heal on, drop a truncated ENABLED-tool JSON fragment; off keeps it.
                        if content_accum and active_tools and auto_heal_tool_calls:
                            content_accum = strip_leading_bare_json_call(
                                content_accum, _enabled_tool_names
                            )
                        if content_accum:
                            yield {"type": "content", "text": content_accum}
                        _meta = _build_metadata_event(
                            _iter_usage, _iter_timings, _iter_finish_reason
                        )
                        if _meta is not None:
                            yield _meta
                        return

                # A cut turn runs no call, siblings included: a healed tail may be half a rewrite.
                if _iter_finish_reason in ("length", "content_filter"):
                    for _pid, _pname in provisional_started_tool_calls.items():
                        if _pid not in resolved_provisional_tool_call_ids:
                            resolved_provisional_tool_call_ids.add(_pid)
                            yield {
                                "type": "tool_end",
                                "tool_name": _pname,
                                "tool_call_id": _pid,
                                "result": TRUNCATED_TOOL_TURN_MESSAGE,
                                "provenance": provisional_tool_provenance(_pname),
                            }
                    # Empty status resets the route cursor; send only text not already streamed.
                    display = _strip_tool_markup(cumulative_display, final = True, force = True)
                    notice = display[len(_last_emitted) :] + ("\n\n" if display else "")
                    yield {"type": "status", "text": ""}
                    yield {
                        "type": "content",
                        "text": notice + TRUNCATED_TOOL_TURN_MESSAGE,
                    }
                    yield _build_metadata_event(_iter_usage, _iter_timings, _iter_finish_reason)
                    return

                # Only a finished turn: a stream cut inside the name could heal to a shorter tool.
                if has_structured_tc and _iter_finish_reason in ("tool_calls", "stop"):
                    tool_controller.fill_empty_arguments(tool_calls)

                _over_cap: list = []
                if tool_calls and not has_structured_tc and len(tool_calls) > 1:
                    _seen_keys: set = set()
                    _last_workspace_key = None
                    # One rerun per piece of new work: `test, edit A, test, edit B, test` keeps
                    # every test, while `read, edit, read, edit` stops replaying and cannot
                    # fill the cap.
                    _novel_kept = 0
                    _novel_at_last_keep: dict = {}
                    _deduped: list = []
                    if not deduplicate_tool_calls:
                        _deduped = tool_calls[:_MAX_TOOL_CALLS_PER_TURN]
                        _over_cap = tool_calls[_MAX_TOOL_CALLS_PER_TURN:]
                    for _tc in tool_calls if deduplicate_tool_calls else ():
                        _fn = _tc.get("function", {}) or {}
                        _key = (_fn.get("name", ""), str(_fn.get("arguments", "")))
                        # An unseeded generator: two identical calls are two outputs, and each is new work.
                        if _reruns_after_new_work(_fn.get("name")) and repeatable(_fn.get("name")):
                            if not reads_only(_fn.get("name")):
                                _novel_kept += 1
                            _novel_at_last_keep[_key] = _novel_kept
                            _last_workspace_key = _key
                        elif _reruns_after_new_work(_fn.get("name")):
                            if _key == _last_workspace_key:
                                continue
                            if _key in _seen_keys:
                                if _novel_kept <= _novel_at_last_keep.get(_key, 0):
                                    continue
                            elif not reads_only(_fn.get("name")):
                                _novel_kept += 1
                            _novel_at_last_keep[_key] = _novel_kept
                            _last_workspace_key = _key
                        # A browser call acts on the page as it is then: two scrolls are two scrolls.
                        # Two identical generate_image calls are two images.
                        elif _key in _seen_keys and not repeatable(_fn.get("name")):
                            continue
                        _seen_keys.add(_key)
                        if len(_deduped) < _MAX_TOOL_CALLS_PER_TURN:
                            _deduped.append(_tc)
                        else:
                            _over_cap.append(_tc)
                    if len(_deduped) + len(_over_cap) != len(tool_calls):
                        logger.info(
                            "GGUF textual fallback: collapsed %d repeated tool call(s) "
                            "in one turn to %d",
                            len(tool_calls),
                            len(_deduped) + len(_over_cap),
                        )
                    if _over_cap:
                        logger.info(
                            "GGUF textual fallback: skipped %d tool call(s) over the "
                            "per-turn limit of %d",
                            len(_over_cap),
                            _MAX_TOOL_CALLS_PER_TURN,
                        )
                    tool_calls = _deduped

                # Truncate before building assistant_msg so extra calls never execute.
                if disable_parallel_tool_use and tool_calls and len(tool_calls) > 1:
                    tool_calls = tool_calls[:1]
                    _over_cap = []

                # After dedupe and the parallel cut; batched Unsloth calls do not run.
                _client_calls = client_tool_calls_in(
                    tool_calls,
                    (client_tool_names or frozenset()) & _enabled_tool_names,
                    tool_controller.resolved_tool_name,
                )
                if _client_calls:
                    for _pid, _pname in provisional_started_tool_calls.items():
                        if _pid not in resolved_provisional_tool_call_ids:
                            resolved_provisional_tool_call_ids.add(_pid)
                            yield {
                                "type": "tool_end",
                                "tool_name": _pname,
                                "tool_call_id": _pid,
                                "result": "",
                                "provenance": provisional_tool_provenance(_pname),
                            }
                    logger.info(
                        f"Returning {len(_client_calls)} client tool call(s) to the caller: "
                        + ", ".join(call["function"]["name"] for call in _client_calls)
                    )
                    yield {"type": "status", "text": ""}
                    yield {
                        "type": "client_tool_calls",
                        "tool_calls": _client_calls,
                        "content": content_text or "",
                    }
                    yield _build_metadata_event(_iter_usage, _iter_timings, "tool_calls")
                    return

                # Progress made: reset stall counters and restore thinking.
                _length_continuations = 0
                _thought_before_retries = ""
                _effective_enable_thinking = enable_thinking
                _effective_reasoning_effort = reasoning_effort
                # Captured before the reset: later records must merge into a resumed partial.
                _merge_into_partial = continue_final_message
                continue_final_message = _caller_continue_final_message
                _accumulated_completion_tokens += (
                    _backfill_usage_from_timings(_iter_usage, _iter_timings) or {}
                ).get("completion_tokens", 0)
                _it = _iter_timings or {}
                _accumulated_predicted_ms += _it.get("predicted_ms", 0)
                _accumulated_predicted_n += _it.get("predicted_n", 0)
                # Reuses llama-server's reported usage (no recount); sent after the first tool starts.
                _pending_context_usage = _context_usage_event(_iter_usage, _iter_timings)

                assistant_msg: dict = {"role": "assistant", "content": content_text}
                if reasoning_accum.strip():
                    assistant_msg["reasoning_content"] = reasoning_accum
                assistant_appended = False
                # Flush no-op feedback after the batch so no suppressed call drops a later one.
                deferred_noop_msgs: list = []
                # Which tools the no-ops concerned, so the flush below can tell a same-tool trailing result.
                deferred_noop_tools: set = set()
                # Per result, so a parallel batch is not squeezed into one result's worth of images.
                batch_mcp_images: list = []
                _batch_marker = object()
                # Where this batch's results start, for the image turn\'s wording.
                batch_conversation_start = len(conversation)

                # Text-path card uses parser default id call_0; a Mistral-style call has its own id
                # and opens a duplicate, so reuse the card's id for the first same-name call.
                _text_provisional_id = _text_args_id if not has_structured_tc else ""
                _started_reads: dict = {}

                def _start_following_reads(_call_index, _host, _key):
                    # Network only: approvals, pricing, the fit and the record stay in call order.
                    _hosts = {_host, *(_started[1] for _started in _started_reads.values())}
                    _keys = {_key, *(_started[0].key for _started in _started_reads.values())}
                    _next = max(_started_reads, default = _call_index) + 1
                    while _next < len(tool_calls) and len(_hosts) < _WEB_FETCH_CONCURRENCY:
                        _function = tool_calls[_next].get("function") or {}
                        # By raw name first: preparing an MCP call can load tools.
                        if str(_function.get("name") or "").strip() != "web_search":
                            return
                        _spec = tool_controller.prepare_call(tool_calls[_next])
                        _next_host = _web_fetch_host(_spec.tool_name, _spec.arguments)
                        if (
                            not _spec.should_execute
                            or _next_host is None
                            or _next_host in _hosts
                            or _spec.key in _keys
                            or compaction_receipt_field(_spec.arguments) is not None
                        ):
                            return
                        _mode, _bypass = live_permissions.apply(permission_mode, bypass_permissions)
                        try:
                            require_tool_access(disable_sandbox = _bypass)
                        except Exception:
                            return
                        if needs_tool_confirmation(
                            confirm_tool_calls = bool(confirm_tool_calls),
                            bypass_permissions = _bypass,
                            permission_mode = _mode,
                            name = _spec.tool_name,
                            arguments = _spec.arguments,
                            is_high_risk = is_high_risk_tool_call,
                            never_needs = never_needs_approval,
                            sandbox_level = sandbox_level,
                            session_id = session_id,
                            thread_id = thread_id,
                        ) or requires_os_isolation(
                            confirm_tool_calls = bool(confirm_tool_calls),
                            bypass_permissions = _bypass,
                            permission_mode = _mode,
                            name = _spec.tool_name,
                            arguments = _spec.arguments,
                            prompted = False,
                            is_high_risk = is_high_risk_tool_call,
                            sandbox_level = sandbox_level,
                        ):
                            return
                        _started_reads[_next] = (
                            _spec,
                            _next_host,
                            StartedUrlRead(
                                _spec.arguments["url"].strip(),
                                None if tool_call_timeout >= 9999 else tool_call_timeout,
                                cancel_event,
                                website_policy,
                            ),
                        )
                        _hosts.add(_next_host)
                        _keys.add(_spec.key)
                        _next += 1

                tool_controller.begin_batch()
                for _call_index, tc in enumerate(tool_calls or []):
                    func = tc.get("function", {})
                    tool_name = func.get("name", "")
                    if (
                        _text_provisional_id
                        and _text_provisional_id in provisional_started_tool_calls
                        and _text_provisional_id not in resolved_provisional_tool_call_ids
                        and tc.get("id") not in provisional_started_tool_calls
                        and provisional_started_tool_calls[_text_provisional_id] == tool_name
                    ):
                        tc = {**tc, "id": _text_provisional_id}
                    provisional_match = tc.get("id") in provisional_started_tool_calls
                    decision = tool_controller.prepare_call(
                        tc,
                        forced = _forced_tool_call_pending,
                        provisional = provisional_match,
                        allowed_tool_names = {forced_name} if forced_name else None,
                    )
                    image_share = None
                    if decision.should_execute and mcp_image is not None:
                        image_share = mcp_image_share(
                            decision.tool_name, decision.arguments, mcp_image
                        )
                        if image_share is not None:
                            decision = tool_controller.reprepare_call(
                                decision,
                                forced = _forced_tool_call_pending,
                                provisional = provisional_match,
                                allowed_tool_names = {forced_name} if forced_name else None,
                            )
                    # The frontend groups a parallel batch into one assistant message by this.
                    decision.provenance["round_id"] = iteration

                    if not decision.should_execute:
                        if provisional_match:
                            resolved_provisional_tool_call_ids.add(decision.tool_call_id)
                            yield {
                                "type": "tool_end",
                                "tool_name": decision.tool_name,
                                "tool_call_id": decision.tool_call_id,
                                "result": "",
                                "provenance": decision.provenance,
                            }
                        completion = tool_controller.record_noop(decision)
                        deferred_noop_msgs.append(completion.model_message())
                        deferred_noop_tools.add(decision.tool_name)
                        if _forced_tool_call_pending:
                            _forced_tool_call_pending = False
                        logger.info(
                            "Suppressed local GGUF tool call as internal no-op: "
                            f"action={decision.action} tool={decision.tool_name}"
                        )
                        continue

                    if not assistant_appended:
                        assistant_msg["tool_calls"] = [decision.as_assistant_tool_call()]
                        # Merges into a resumed partial, so a continued turn that calls a tool stays one assistant message.
                        append_assistant_turn(
                            conversation,
                            assistant_msg,
                            continue_final_message = _merge_into_partial,
                        )
                        assistant_appended = True
                    else:
                        assistant_msg.setdefault("tool_calls", []).append(
                            decision.as_assistant_tool_call()
                        )

                    # Bypass wins here too, so a direct internal caller with both
                    # flags never prompts. "auto" pauses only high-risk calls; "off"
                    # pauses only a high-risk python/terminal call without OS isolation.
                    permission_mode, bypass_permissions = live_permissions.apply(
                        permission_mode, bypass_permissions
                    )
                    python_analyses = (
                        PythonCallAnalyses() if decision.tool_name == "python" else None
                    )
                    needs_confirm = needs_tool_confirmation(
                        confirm_tool_calls = bool(confirm_tool_calls),
                        bypass_permissions = bypass_permissions,
                        permission_mode = permission_mode,
                        name = decision.tool_name,
                        arguments = decision.arguments,
                        is_high_risk = is_high_risk_tool_call,
                        never_needs = never_needs_approval,
                        sandbox_level = sandbox_level,
                        session_id = session_id,
                        thread_id = thread_id,
                        python_analyses = python_analyses,
                    )
                    needs_confirm = needs_confirm or image_share is not None
                    strict_isolation = requires_os_isolation(
                        confirm_tool_calls = bool(confirm_tool_calls),
                        bypass_permissions = bypass_permissions,
                        permission_mode = permission_mode,
                        name = decision.tool_name,
                        arguments = decision.arguments,
                        prompted = needs_confirm,
                        is_high_risk = is_high_risk_tool_call,
                        sandbox_level = sandbox_level,
                        python_analyses = python_analyses,
                    )
                    approval_id = new_approval_id() if needs_confirm else ""
                    decision_slot = (
                        begin_tool_decision(session_id, approval_id) if needs_confirm else None
                    )
                    bind_permission_upgrade(
                        decision_slot, live_permissions, eligible = image_share is None
                    )
                    if needs_confirm:
                        note_host_access(approval_id, decision.tool_name, decision.arguments)
                    start_event = decision.tool_start_event()
                    start_event["approval_id"] = approval_id
                    start_event["awaiting_confirmation"] = needs_confirm
                    if image_share is not None:
                        start_event["image_disclosure"] = image_share["disclosure"]
                    if needs_confirm:
                        sandbox_paths = sandbox_paths_for_card(
                            decision.tool_name, decision.arguments, session_id, sandbox_level
                        )
                        if sandbox_paths is not None:
                            start_event["sandbox_paths"] = sandbox_paths

                    try:
                        # Gated calls are not running yet; a counting badge while waiting on a human reads as a hang.
                        yield {
                            "type": "status",
                            "text": (
                                awaiting_approval_status(decision.tool_name)
                                if needs_confirm
                                else decision.status_text
                            ),
                        }
                        yield start_event
                        if needs_confirm and _pending_context_usage is not None:
                            # Nothing runs while a human decides, so the meter need not wait for it.
                            yield _pending_context_usage
                            _pending_context_usage = None

                        _decision = (
                            wait_tool_decision(
                                decision_slot,
                                approval_id,
                                cancel_event = cancel_event,
                            )
                            if decision_slot is not None
                            else None
                        )
                        # Read before decision_slot is dropped in the deny branch.
                        _decision_reason = decision_reason(decision_slot)
                        permission_mode, bypass_permissions = live_permissions.apply(
                            permission_mode, bypass_permissions
                        )
                        if bypass_permissions:
                            strict_isolation = False
                        if _decision is not None and _decision != "deny":
                            # tool_approved first: the route forwards it before retaking the model slot.
                            yield decision.tool_approved_event(approval_id)
                            yield {"type": "status", "text": decision.status_text}
                        if _decision == "deny":
                            decision_slot = None
                            _forced_choice_resolved = True
                            resolved_provisional_tool_call_ids.add(decision.tool_call_id)
                            # Unanswered approval is not a user decision; this text is the call's only account once buttons go.
                            _denied_text = (
                                TOOL_APPROVAL_EXPIRED_MESSAGE
                                if _decision_reason == DECISION_EXPIRED
                                else TOOL_REJECTED_MESSAGE
                            )
                            yield {
                                "type": "tool_end",
                                "tool_name": decision.tool_name,
                                "tool_call_id": decision.tool_call_id,
                                "result": _denied_text,
                                "provenance": decision.provenance,
                            }
                            denied_message = {
                                "role": "tool",
                                "name": decision.tool_name,
                                "content": _denied_text,
                            }
                            if decision.tool_call_id:
                                denied_message["tool_call_id"] = decision.tool_call_id
                                _tool_card_by_message[id(denied_message)] = decision.tool_call_id
                            conversation.append(denied_message)
                            # Refused args are rendered; compact them or the context overflows.
                            if decision.tool_call_id:
                                conversation[:] = compact_refused_tool_arguments(
                                    conversation, decision.tool_call_id
                                )
                                # Rebuilt, not mutated: rebind the handle or later calls land on a stale object.
                                for _dmsg in reversed(conversation):
                                    if _dmsg.get("role") != "assistant":
                                        continue
                                    if any(
                                        (_tc or {}).get("id") == decision.tool_call_id
                                        for _tc in (_dmsg.get("tool_calls") or [])
                                    ):
                                        assistant_msg = _dmsg
                                        break
                            if _forced_tool_call_pending:
                                _forced_tool_call_pending = False
                            continue
                        decision_slot = None
                    finally:
                        if decision_slot is not None:
                            abort_tool_decision(decision_slot, approval_id)

                    # Conservative estimate only decides whether to run the exact count, never whether to refuse; base64 is about 1 char per token.
                    _unservable_text: Optional[str] = None
                    # Set when the gate runs an oversized call rather than refusing, since compaction will reclaim room.
                    _compact_after_execution = False
                    # Exact count of the prompt compaction WILL produce, so the result budget below is priced against it.
                    _compacted_turn_tokens: Optional[int] = None
                    # Prompt ceiling the rescue priced this result against; set inside the worker-thread closure.
                    _rescue_ceiling: list = [None]
                    if self._effective_context_length:
                        # This iteration's cap, like every other sizing decision in it.
                        _room_target = prompt_budget(
                            self._effective_context_length, _iteration_max_tokens
                        )
                        # Conservative estimate gates the exact count; base64 is ~1 char/token.
                        if (
                            estimate_messages_tokens_conservative(
                                self._countable_messages(conversation)
                            )
                            > 0.7 * _room_target
                        ):
                            # Templates render tool_calls only after a tool reply; add a stub.
                            _probe_message: dict = {
                                "role": "tool",
                                "name": decision.tool_name,
                                "content": "",
                            }
                            if decision.tool_call_id:
                                _probe_message["tool_call_id"] = decision.tool_call_id
                            _compacted_calls = 0
                            for _attempt in range(2):
                                try:
                                    _turn_tokens = self.count_chat_tokens(
                                        neutralize_control_markup_in_messages(
                                            self._countable_messages(
                                                [*conversation, _probe_message]
                                            ),
                                            _markup_cache,
                                            self.markup_profile,
                                        ),
                                        None,
                                        safe_tools,
                                        strict = True,
                                        chat_template_kwargs = _reasoning_kw,
                                    )
                                except Exception:
                                    # Count failed: run it and let llama-server decide.
                                    logger.debug(
                                        "pre-execution fit: prompt count failed",
                                        exc_info = True,
                                    )
                                    break
                                if turn_is_servable(
                                    self._effective_context_length, max_tokens, _turn_tokens
                                ):
                                    break
                                if _attempt == 0:
                                    # Compact history first, then re-price against the real tokenizer instead of trusting the saving.
                                    _compacted, _n = compact_newest_tool_arguments(
                                        conversation,
                                        protect_last = 1,
                                        tokens_to_free = turn_overflow_tokens(
                                            self._effective_context_length, _turn_tokens
                                        ),
                                        fits = lambda fitted: turn_is_servable(
                                            self._effective_context_length,
                                            max_tokens,
                                            _fit_count_tokens(
                                                [*fitted, _probe_message],
                                                safe_tools,
                                                _reasoning_kw,
                                            ),
                                        ),
                                    )
                                    if _n:
                                        _where = _compaction_change_note(
                                            conversation,
                                            _compacted,
                                            lambda prefix: _fit_count_tokens(
                                                prefix, safe_tools, _reasoning_kw
                                            ),
                                        )
                                        conversation[:] = _compacted
                                        # A batch adds its next calls to this handle, so point it at the rebuilt message.
                                        assistant_msg = _message_with_call(
                                            conversation, decision.tool_call_id, assistant_msg
                                        )
                                        _compacted_calls = _n
                                        logger.info(
                                            "Compacted arguments of %d completed tool call(s) "
                                            "to fit the context window%s",
                                            _n,
                                            _where,
                                        )
                                        continue
                                # The refusal renders the call arguments, so compact them too or the next generation overflows the window; nothing ran, so nothing on disk reflects them.
                                if decision.tool_call_id:
                                    _as_if_run = compact_executed_call_arguments(
                                        [*conversation, _probe_message],
                                        decision.tool_call_id,
                                    )
                                    try:
                                        _after_tokens = self.count_chat_tokens(
                                            neutralize_control_markup_in_messages(
                                                self._countable_messages(_as_if_run),
                                                _markup_cache,
                                                self.markup_profile,
                                            ),
                                            None,
                                            safe_tools,
                                            strict = True,
                                            chat_template_kwargs = _reasoning_kw,
                                        )
                                    except Exception:
                                        _after_tokens = None
                                    if _after_tokens is not None and turn_is_servable(
                                        self._effective_context_length,
                                        max_tokens,
                                        _after_tokens,
                                    ):
                                        _compact_after_execution = True
                                        _compacted_turn_tokens = _after_tokens
                                        logger.info(
                                            "Running %s despite a %d-token turn: compacting "
                                            "its own arguments afterwards brings the next "
                                            "prompt to %d, so the file gets written",
                                            decision.tool_name,
                                            _turn_tokens,
                                            _after_tokens,
                                        )
                                        break
                                from core.inference import context_refusal  # noqa: PLC0415

                                _unservable_text = context_refusal.describe_unservable_tool_call(
                                    decision.tool_name,
                                    _turn_tokens,
                                    self._effective_context_length,
                                    compacted_calls = _compacted_calls,
                                )
                                logger.warning(
                                    "Refused %s before execution: prompt would be %d tokens "
                                    "against a %d-token window",
                                    decision.tool_name,
                                    _turn_tokens,
                                    self._effective_context_length,
                                )
                                break

                    if _unservable_text is not None:
                        # Same as the user-denied path: no new frontend case; the model reads a result, not a stalled stream.
                        resolved_provisional_tool_call_ids.add(decision.tool_call_id)
                        yield {
                            "type": "tool_end",
                            "tool_name": decision.tool_name,
                            "tool_call_id": decision.tool_call_id,
                            "result": _unservable_text,
                            "provenance": decision.provenance,
                        }
                        _refused_message = {
                            "role": "tool",
                            "name": decision.tool_name,
                            "content": _unservable_text,
                        }
                        if decision.tool_call_id:
                            _refused_message["tool_call_id"] = decision.tool_call_id
                            _tool_card_by_message[id(_refused_message)] = decision.tool_call_id
                        conversation.append(_refused_message)
                        # The refusal renders the call's arguments, so compact them too.
                        _before_refused_compaction = len(json.dumps(conversation, default = str))
                        conversation[:] = compact_refused_tool_arguments(
                            conversation, decision.tool_call_id
                        )
                        _after_refused_compaction = len(json.dumps(conversation, default = str))
                        if _after_refused_compaction < _before_refused_compaction:
                            logger.info(
                                "Compacted refused %s arguments: %d -> %d chars",
                                decision.tool_name,
                                _before_refused_compaction,
                                _after_refused_compaction,
                            )
                        if _forced_tool_call_pending:
                            _forced_tool_call_pending = False
                        # Worker thread so output streams while the tool blocks; result is byte-identical to a direct call; _invoke_tool fills _last_result_budget for the log.
                        _forced_choice_resolved = True
                        # Compaction above rebuilt this assistant turn, so the handle the batch appends to is stale.
                        for _rmsg in reversed(conversation):
                            if _rmsg.get("role") != "assistant":
                                continue
                            if any(
                                (_tc or {}).get("id") == decision.tool_call_id
                                for _tc in (_rmsg.get("tool_calls") or [])
                            ):
                                assistant_msg = _rmsg
                                break
                        continue

                    _effective_timeout = None if tool_call_timeout >= 9999 else tool_call_timeout
                    # RAG: cap paraphrased KB re-searches that slip past the dup guard.
                    if (
                        decision.tool_name in RAG_SEARCH_TOOLS
                        and _kb_search_count >= RAG_MAX_SEARCHES_PER_TURN
                    ):
                        result = RAG_SEARCH_CAP_NUDGE
                    else:
                        # Worker thread so stdout and SSE heartbeats stream while the tool blocks;
                        # result is byte-identical to a direct call; _invoke_tool fills
                        # _last_result_budget, a list outliving the closure, for the log.
                        _last_result_budget: list = ["<not passed>"]

                        # Only a call the user answered: the executor lets it reach the host paths it names.
                        _host_access_approved = _decision not in (None, "deny")
                        _started_spec, _, _started_read = _started_reads.pop(
                            _call_index, (None, None, None)
                        )
                        if (
                            _started_spec is None
                            or _started_spec.key != decision.key
                            or needs_confirm
                            or strict_isolation
                        ):
                            _started_read = None
                        _read_host = _web_fetch_host(decision.tool_name, decision.arguments)
                        if (
                            _read_host is not None
                            and not forced_name
                            and mcp_image is None
                            and not (cancel_event is not None and cancel_event.is_set())
                            and accepts_kwarg(execute_tool, "started_read")
                        ):
                            _start_following_reads(_call_index, _read_host, decision.key)

                        def _invoke_tool(
                            _output_callback,
                            _decision = decision,
                            _approved = _host_access_approved,
                            _strict = strict_isolation,
                            _read = _started_read,
                            _analyses = python_analyses,
                        ):
                            # Bound top_k to the room left: the result lands in the protected tool exchange, so an oversized top_k ends the turn in an unrecoverable context error.
                            kwargs = dict(
                                cancel_event = cancel_event,
                                timeout = _effective_timeout,
                                session_id = session_id,
                                thread_id = thread_id,
                                rag_scope = rag_scope,
                                disable_sandbox = bypass_permissions,
                            )
                            if website_policy:
                                kwargs["website_policy"] = website_policy
                            # Run unasked only because the OS sandbox was on: refuse if it is not any more.
                            if _strict and accepts_kwarg(execute_tool, "tool_execution_mode"):
                                kwargs["tool_execution_mode"] = "required"
                            elif runs_without_os_sandbox(
                                _decision.tool_name, sandbox_level
                            ) and accepts_kwarg(execute_tool, "tool_execution_mode"):
                                kwargs["tool_execution_mode"] = "software"
                            # Same filter as forced recall: no search reaches refused siblings.
                            if accepts_kwarg(execute_tool, "conversation_branch"):
                                kwargs["conversation_branch"] = _extend_live_branch(conversation)
                            if _approved and accepts_kwarg(execute_tool, "host_access_approved"):
                                kwargs["host_access_approved"] = True
                            # Exact count with the catalogue, recomputed on every search: a cached count misses the loop's new exchanges; the offset is only the fallback.
                            if self._effective_context_length:
                                _exact_prompt_tokens: Optional[int] = None
                                # When compaction will run, price the result against the compacted prompt, or a large call gets a near-zero budget and its output is thrown away.
                                _size_probe: dict = {
                                    "role": "tool",
                                    "name": decision.tool_name,
                                    "content": "",
                                }
                                if decision.tool_call_id:
                                    _size_probe["tool_call_id"] = decision.tool_call_id
                                try:
                                    _exact_prompt_tokens = self.count_chat_tokens(
                                        neutralize_control_markup_in_messages(
                                            self._countable_messages([*conversation, _size_probe]),
                                            _markup_cache,
                                            self.markup_profile,
                                        ),
                                        None,
                                        safe_tools,
                                        strict = True,
                                        chat_template_kwargs = _reasoning_kw,
                                    )
                                except Exception:
                                    logger.debug(
                                        "recall budget: exact prompt count failed",
                                        exc_info = True,
                                    )
                                _spent = (
                                    _compacted_turn_tokens
                                    if _compact_after_execution and _compacted_turn_tokens
                                    else _exact_prompt_tokens
                                    if _exact_prompt_tokens is not None
                                    else estimate_messages_tokens_dense(
                                        self._countable_messages(conversation)
                                    )
                                    + (
                                        _prompt_token_offset
                                        if _prompt_token_offset is not None
                                        else estimate_messages_tokens_dense(safe_tools or [])
                                    )
                                )
                                # Caps what any result adds before the next prompt overflows, for
                                # every tool; the old window-share cap never fell as the thread
                                # filled, so late results claimed as much as early ones; nothing
                                # downstream recovers since the fit protects the newest turn.
                                if accepts_kwarg(execute_tool, "result_budget_tokens"):
                                    _pending = list(tool_calls or [])[_call_index + 1 :]
                                    _pending_msgs = [
                                        {
                                            "role": "assistant",
                                            "content": json.dumps(_call, default = str),
                                        }
                                        for _call in _pending
                                    ]
                                    # reserve the notice before sharing space among retained results.
                                    if _over_cap:
                                        _pending_msgs.append(
                                            tool_call_limit_nudge(
                                                _over_cap, _MAX_TOOL_CALLS_PER_TURN
                                            )
                                        )
                                    _pending_args = 0
                                    _pending_exact = True
                                    if _pending_msgs:
                                        try:
                                            _pending_args = self.count_chat_tokens(
                                                _pending_msgs, None, None, strict = True
                                            )
                                        except Exception:
                                            logger.debug(
                                                "result budget: pending call count failed",
                                                exc_info = True,
                                            )
                                            _pending_exact = False
                                            _pending_args = 2 * estimate_messages_tokens_dense(
                                                _pending_msgs
                                            )
                                    # This iteration's cap, not the caller's whole one. A
                                    # recovery turn with 100 of 1000 tokens left had the
                                    # result priced as if 1000 were still to come, which
                                    # reserves room away and can starve a read the request
                                    # had space for.
                                    _result_max_tokens = _iteration_max_tokens
                                    # Auto-compaction off, prompt_budget's quarter-window reply
                                    # reserve emptied results past 75% of the window (#13784); the
                                    # admission gate's reply floor prices only exact counts with no
                                    # unpriced media; the quarter reserve covers either error.
                                    if (
                                        context_overflow != "truncate_oldest"
                                        and (
                                            _exact_prompt_tokens is not None
                                            or (_compact_after_execution and _compacted_turn_tokens)
                                        )
                                        and _pending_exact
                                        and messages_without_unpriced_media(conversation)
                                        is conversation
                                    ):
                                        _ctx = self._effective_context_length
                                        _requested = (
                                            _iteration_max_tokens
                                            if _iteration_max_tokens and _iteration_max_tokens > 0
                                            else _ctx
                                        )
                                        _reserve = min(_requested, _reply_floor(_ctx))
                                        # Images join after batch, unpriced, this call's too.
                                        _images = sum(map(len, batch_mcp_images))
                                        if (
                                            mcp_is_image_tool(decision.tool_name)
                                            and image_share is None
                                            and self.is_vision
                                        ):
                                            _images += MCP_MAX_MODEL_IMAGES
                                        if _images:
                                            _reserve += min(
                                                MCP_MAX_TOTAL_MODEL_IMAGES, _images
                                            ) * _mcp_image_tokens(self)
                                        _result_max_tokens = min(
                                            _reserve, _requested, max(1, _ctx // 4)
                                        )
                                    _result_budget = tool_result_budget(
                                        self._effective_context_length,
                                        _result_max_tokens,
                                        _spent + _pending_args,
                                    ) // (len(_pending) + 1)
                                    # A near-zero budget yields only a truncation notice: price as if every call were compacted, compact newest-first once it returns (#21522).
                                    if (
                                        _result_budget < _MIN_USEFUL_RESULT_TOKENS
                                        or _turn_rescued[0] is not None
                                    ) and self._effective_context_length:
                                        _compact_after = _result_budget < _MIN_USEFUL_RESULT_TOKENS
                                        _every, _n_every = compact_completed_tool_arguments(
                                            conversation, protect_last = 1
                                        )
                                        _spent_every = None
                                        if _n_every:
                                            try:
                                                # Same stand-in reply as initial sizing; else reply-gated templates drop this call's args from count.
                                                _spent_every = _fit_count_tokens(
                                                    [*_every, _size_probe],
                                                    safe_tools,
                                                    _reasoning_kw,
                                                )
                                            except Exception:
                                                logger.debug(
                                                    "result budget rescue: count failed",
                                                    exc_info = True,
                                                )
                                        if _spent_every is not None:
                                            _rescued = tool_result_budget(
                                                self._effective_context_length,
                                                # Same cap as the first pricing, else the rescue
                                                # measures a different request.
                                                _result_max_tokens,
                                                _spent_every + _pending_args,
                                            ) // (len(_pending) + 1)
                                            if (
                                                _rescued > _result_budget
                                                and not _compact_after
                                                and _turn_rescued[0] is not _batch_marker
                                            ):
                                                # A later call leaves half the extra room to the call after it, which one greedy result would starve.
                                                _rescued = (_result_budget + _rescued) // 2
                                            if _rescued > _result_budget:
                                                logger.info(
                                                    "Result budget for %s was %d; it is %d against "
                                                    "the prompt with %d completed call(s) compacted "
                                                    "(%d -> %d tokens)",
                                                    decision.tool_name,
                                                    _result_budget,
                                                    _rescued,
                                                    _n_every,
                                                    _spent,
                                                    _spent_every,
                                                )
                                                _result_budget = _rescued
                                                _compact_after = True
                                        # Armed even when no room is won or the count fails; otherwise the next fit drops turns instead of compacting.
                                        if _n_every and _compact_after:
                                            _rescue_ceiling[0] = tool_result_budget(
                                                self._effective_context_length,
                                                _result_max_tokens,
                                                _pending_args,
                                            )
                                            _turn_rescued[0] = _batch_marker
                                    if (
                                        _read_host is not None
                                        and _preflight_succeeded
                                        and _iteration_can_reset
                                        and _request_uses_checkpoint(context_policy)
                                        and _result_budget
                                        < int(self._effective_context_length * _PAGE_CONTEXT_SHARE)
                                        and not forced_name
                                        and not _pending
                                        and not batch_mcp_images
                                        and not deferred_noop_msgs
                                        and not _over_cap
                                        and not has_unpriced_media(conversation)
                                    ):
                                        from core.inference.checkpoint import fit_checkpoint_context

                                        probe = [*conversation, _size_probe]
                                        if _compact_after_execution:
                                            probe = compact_executed_call_arguments(
                                                probe, decision.tool_call_id
                                            )
                                        try:
                                            _, preview = fit_checkpoint_context(
                                                probe,
                                                context_length = self._effective_context_length,
                                                max_tokens = max_tokens,
                                                count_tokens = lambda fitted: _fit_count_tokens(
                                                    fitted, safe_tools, _reasoning_kw
                                                ),
                                                protected_message_ids = _rolling_anchor_ids,
                                                can_reset = lambda: not _archive_is_degraded(),
                                                searchable = "search_conversation"
                                                in _enabled_tool_names,
                                                estimate_message = self._estimate_countable_message,
                                                headroom_ratio = compaction_headroom_ratio,
                                                force_reset = True,
                                            )
                                            if preview and preview.get("checkpoint_started"):
                                                _result_budget = max(
                                                    _result_budget,
                                                    tool_result_budget(
                                                        self._effective_context_length,
                                                        max_tokens,
                                                        preview["prompt_tokens_after"]
                                                        + _pending_args,
                                                    )
                                                    // (len(_pending) + 1),
                                                )
                                        except Exception:
                                            logger.debug(
                                                "Web result checkpoint preview failed",
                                                exc_info = True,
                                            )
                                    kwargs["result_budget_tokens"] = _result_budget
                                    _last_result_budget[0] = kwargs["result_budget_tokens"]
                                    # Known before the tool runs; the repeat guard below would only reach it three calls later.
                                    _starved_call[0] = _result_budget < _MIN_USEFUL_RESULT_TOKENS
                                if accepts_kwarg(execute_tool, "conversation_budget_tokens"):
                                    if accepts_kwarg(execute_tool, "conversation_token_counter"):
                                        # Hand over the tokenizer: char estimates undercount dense ASCII.
                                        kwargs["conversation_token_counter"] = lambda text: (
                                            self.count_chat_tokens(
                                                [{"role": "tool", "content": text}],
                                                None,
                                                None,
                                                strict = False,
                                            )
                                        )
                                    # Result and reply are protected on the next fit, so the result cannot spend the whole shared budget.
                                    kwargs["conversation_budget_tokens"] = _retrieval_budget(
                                        self._effective_context_length,
                                        # Iteration cap: a near-spent continuation must not reserve the whole allowance and starve recall.
                                        _iteration_max_tokens,
                                        _spent,
                                        reply_returns = True,
                                    )
                            if accepts_output_callback(execute_tool):
                                kwargs["output_callback"] = _output_callback
                            kwargs.update(search_images_kwargs(execute_tool, _decision.tool_name))
                            if image_share is not None:
                                kwargs["mcp_image"] = image_share["image"]
                            if _read is not None:
                                kwargs["started_read"] = _read
                            if _analyses is not None and accepts_kwarg(
                                execute_tool, "python_analyses"
                            ):
                                kwargs["python_analyses"] = _analyses
                            if offers_background_tasks(tools) and accepts_kwarg(
                                execute_tool, "background_tasks"
                            ):
                                kwargs["background_tasks"] = True
                            return execute_tool(
                                _decision.tool_name,
                                _decision.arguments,
                                **kwargs,
                            )

                        # Without this the handler below re-raises and a bad argument kills the
                        # whole answer; the other two loops hand a raising tool's failure back.
                        _started_events = (
                            (_pending_context_usage,) if _pending_context_usage is not None else ()
                        )
                        _pending_context_usage = None
                        try:
                            result = yield from stream_tool_execution(
                                _invoke_tool,
                                tool_name = decision.tool_name,
                                tool_call_id = decision.tool_call_id,
                                cancel_event = cancel_event,
                                started_events = _started_events,
                            )
                        except _LlamaStreamCancelled:
                            # Nudge only on evidence of truncation, since short results like OK can be complete; a false nudge makes the model discard a write or repeat it.
                            raise
                        except Exception as _tool_exc:
                            if cancel_event is not None and cancel_event.is_set():
                                raise
                            logger.exception(
                                "Tool %s raised: %s",
                                decision.tool_name,
                                _tool_exc,
                            )
                            result = f"Error: tool raised an exception: {_tool_exc}"
                        if decision.tool_name in RAG_SEARCH_TOOLS:
                            _kb_search_count += 1
                    # Logs actual cost beside allowance: only the pair tells an undelivered budget from an ignored one.
                    logger.info(
                        "tool result: name=%s budget_tokens=%s chars=%d",
                        decision.tool_name,
                        _last_result_budget[0],
                        len(result) if isinstance(result, str) else -1,
                    )
                    # Result was priced at zero before the call ran; tell the model now, not after three calls prove it.
                    _result_was_starved = False
                    # Nudge only on evidence of truncation: short results like 'OK' can be complete.
                    if (
                        _starved_call[0]
                        and isinstance(result, str)
                        and (not result.strip() or _is_window_notice(result))
                    ):
                        _starved_call[0] = False
                        _result_was_starved = True
                        logger.info(
                            "%s ran with a result budget below %d; telling the model the "
                            "window cannot carry the result",
                            decision.tool_name,
                            _MIN_USEFUL_RESULT_TOKENS,
                        )
                        result = _note_before_envelopes(
                            result,
                            decision.tool_name,
                            lambda body: _starved_result_message(decision.tool_name, body),
                        )
                    else:
                        # Cleared either way: it describes THIS call's budget, else the notice would pass to the next call.
                        _starved_call[0] = False

                    # ── No-progress guard: the same answer, over and over ──
                    # No-progress guard keyed on the RESULT, so it never fires while results change.
                    if isinstance(result, str):
                        # Arguments are in the key unless the result is the window's own truncation notice.
                        _result_key = (
                            decision.tool_name,
                            hashlib.sha1(result.encode("utf-8", "replace")).hexdigest(),
                            None
                            if _result_was_starved or _is_window_notice(result)
                            else hashlib.sha1(
                                json.dumps(decision.arguments, sort_keys = True, default = str).encode(
                                    "utf-8", "replace"
                                )
                            ).hexdigest(),
                        )
                        if _result_key == _last_tool_result_key[0]:
                            _identical_result_runs[0] += 1
                        else:
                            _last_tool_result_key[0] = _result_key
                            _identical_result_runs[0] = 1
                        if _identical_result_runs[0] >= _MAX_IDENTICAL_TOOL_RESULTS:
                            logger.info(
                                "%s returned the same result %d times; saying so instead of "
                                "letting the turn spend itself repeating it",
                                decision.tool_name,
                                _identical_result_runs[0],
                            )
                            # Told, not silently stopped: the model can still finish another way,
                            # and stopping a healthy turn trades a dead end for a worse one.
                            result = _note_before_envelopes(
                                result,
                                decision.tool_name,
                                lambda body: _repeated_result_message(
                                    decision.tool_name, _identical_result_runs[0], body
                                ),
                            )
                            _identical_result_runs[0] = 0
                            _last_tool_result_key[0] = None
                    completion = tool_controller.record_result(decision, result)
                    resolved_provisional_tool_call_ids.add(decision.tool_call_id)
                    # Reset so the post-tool nudge isn't swallowed as a repeat.
                    _last_reprompt_text = ""
                    # MCP loads don't count; a budget of one could never call what it found.
                    if decision.tool_name != "mcp_tool_search":
                        _turn_executed_real_tool = True
                    _forced_choice_resolved = True
                    _tool_end = completion.tool_end_event()
                    yield _tool_end
                    _tool_message = completion.tool_message()
                    _rebuilt_turn = False
                    _result_ceiling = _rescue_ceiling[0]
                    # The rescue priced this result against room only compaction frees: free what it took.
                    if _result_ceiling is not None:

                        def _with_result(fitted, _message = _tool_message):
                            return _fit_count_tokens([*fitted, _message], safe_tools, _reasoning_kw)

                        try:
                            _with_result_tokens = _with_result(conversation)
                        except Exception:
                            logger.debug("rescued result: prompt count failed", exc_info = True)
                            _with_result_tokens = None
                        if _with_result_tokens is None:
                            # Unverified, so apply the compaction the budget assumed rather than overflow the next fit.
                            _fitted, _n_fitted = compact_completed_tool_arguments(
                                conversation, protect_last = 1
                            )
                            _why = "its prompt could not be counted"
                        elif _with_result_tokens > _result_ceiling:
                            _fitted, _n_fitted = compact_newest_tool_arguments(
                                conversation,
                                protect_last = 1,
                                tokens_to_free = _with_result_tokens - _result_ceiling,
                                fits = lambda fitted: _with_result(fitted) <= _result_ceiling,
                            )
                            _why = (
                                f"prompt was {_with_result_tokens} tokens against a "
                                f"{_result_ceiling}-token ceiling"
                            )
                        else:
                            _n_fitted = 0
                        if _n_fitted:
                            _where = _compaction_change_note(
                                conversation,
                                _fitted,
                                lambda prefix: _fit_count_tokens(prefix, safe_tools, _reasoning_kw),
                            )
                            conversation[:] = _fitted
                            _rebuilt_turn = True
                            logger.info(
                                "Compacted %d completed tool call(s) for the %s result: %s%s",
                                _n_fitted,
                                decision.tool_name,
                                _why,
                                _where,
                            )
                    conversation.append(_tool_message)
                    if _tool_end.get("tool_call_id"):
                        _tool_card_by_message[id(conversation[-1])] = _tool_end["tool_call_id"]
                    # Parse images only for a model shown them; the marker test runs first.
                    _completion_images = (
                        completion.mcp_images()
                        if mcp_images_mentioned_in(completion.result or "") and self.is_vision
                        else []
                    )
                    if _completion_images:
                        batch_mcp_images.append(_completion_images)
                    if _compact_after_execution and decision.tool_call_id:
                        _before_len = len(json.dumps(conversation, default = str))
                        conversation[:] = compact_executed_call_arguments(
                            conversation, decision.tool_call_id
                        )
                        logger.info(
                            "Compacted %s arguments after running it: %d -> %d chars",
                            decision.tool_name,
                            _before_len,
                            len(json.dumps(conversation, default = str)),
                        )
                        _rebuilt_turn = True
                    if _rebuilt_turn:
                        assistant_msg = _message_with_call(
                            conversation, decision.tool_call_id, assistant_msg
                        )

                    if _forced_tool_call_pending:
                        _forced_tool_call_pending = False

                # Loop-ending turn offers no tools, so this notice must not ask for a retry; it rides the result.
                _over_cap_final = bool(_over_cap) and (
                    tool_controller.force_final_answer
                    or not tool_controller.has_active_tools()
                    or (_turn_executed_real_tool and _tool_iters_done + 1 >= max_tool_iterations)
                    # Fold feedback only into a result from the SAME tool, since templates label the block with the tool name; a retry notice for skipped calls is never folded.
                    or iteration + 1 >= max_tool_iterations + _extra + _continuation_credits
                )
                _final_over_cap = _over_cap if _over_cap_final else []
                if _over_cap_final:
                    _over_cap = []
                if _over_cap:
                    deferred_noop_msgs.append(
                        tool_call_limit_nudge(
                            _over_cap,
                            _MAX_TOOL_CALLS_PER_TURN,
                            unavailable_tools = {
                                _limit_decision.tool_name
                                for _call in _over_cap
                                if (_limit_decision := tool_controller.prepare_call(_call)).action
                                in ("disabled", "render_html_repeat")
                            },
                        )
                    )
                # Mixed batch: fold feedback into the real tool result, not a new user turn
                # (templates hide this turn's reasoning), only if SAME tool (gemma-4.jinja labels
                # result by tool name); retry notice for skipped calls never folded: read as result
                # tail, calls not re-issued.
                _fold_target_matches = (
                    not _over_cap
                    and len(deferred_noop_tools) == 1
                    and bool(conversation)
                    and conversation[-1].get("role") == "tool"
                    and conversation[-1].get("name") in deferred_noop_tools
                )
                if deferred_noop_msgs and assistant_appended and _fold_target_matches:
                    if not _attach_internal_feedback_to_tool_result(
                        deferred_nudge_text(deferred_noop_msgs)
                    ):
                        append_deferred_nudges(conversation, deferred_noop_msgs)
                elif deferred_noop_msgs and assistant_appended:
                    append_deferred_nudges(conversation, deferred_noop_msgs)
                else:
                    # Blank trace is not a turn: reuse the field's emptiness test so whitespace-only splits add nothing.
                    if not assistant_appended and (
                        content_text or assistant_msg.get("reasoning_content") or _resumed_reasoning
                    ):
                        if assistant_msg.get("reasoning_content") or _resumed_reasoning:
                            # Whole thought: the nudge below hides the original's field.
                            assistant_msg["content"] = neutralize_control_markup(
                                _resumed_reasoning + reasoning_accum,
                                self.markup_profile,
                            )
                            _continued_partial = (
                                trailing_assistant_text(conversation)
                                if continue_final_message
                                else None
                            )
                            if _continued_partial and not _continued_partial.endswith("\n"):
                                assistant_msg["content"] = f"\n{assistant_msg['content']}"
                            if content_text:
                                assistant_msg["content"] += f"\n{content_text}"
                            assistant_msg.pop("reasoning_content", None)
                        append_assistant_turn(
                            conversation,
                            assistant_msg,
                            continue_final_message = _merge_into_partial,
                        )
                        if _resumed_reasoning:
                            conversation[-1].pop("reasoning_content", None)
                        assistant_appended = True
                    append_deferred_nudges(conversation, deferred_noop_msgs)
                if _final_over_cap:
                    _limit_text = tool_call_limit_nudge(
                        _final_over_cap, _MAX_TOOL_CALLS_PER_TURN, final = True
                    )["content"]
                    # Same rule as _fold_target_matches.
                    _limit_names = {
                        (_tc.get("function") or {}).get("name") for _tc in _final_over_cap
                    }
                    _limit_foldable = (
                        bool(conversation)
                        and conversation[-1].get("role") == "tool"
                        and _limit_names == {conversation[-1].get("name")}
                    )
                    if not (
                        _limit_foldable and _attach_internal_feedback_to_tool_result(_limit_text)
                    ):
                        if deferred_noop_msgs and conversation[-1].get("role") == "user":
                            conversation[-1] = {
                                **conversation[-1],
                                "content": f"{conversation[-1]['content']}\n\n{_limit_text}",
                            }
                        else:
                            conversation.append({"role": "user", "content": _limit_text})

                if batch_mcp_images and self.is_vision:
                    # One block after the batch: 'the tool call above' fits one result; with several it says so instead.
                    _batch_results = sum(
                        1
                        for m in conversation[batch_conversation_start:]
                        if isinstance(m, dict) and m.get("role") == "tool"
                    )
                    append_mcp_image_turn(
                        conversation,
                        batch_mcp_images,
                        per_result = True,
                        owned = loop_mcp_image_parts,
                        lead = MCP_DETACHED_IMAGE_TURN_TEXT
                        if _batch_results != 1
                        else MCP_IMAGE_TURN_TEXT,
                        # A compacting chat keeps every picture and lets the fit make room, so
                        # the prompt stays append-only and the prefix cache warm (#18231).
                        limit = None if _compacts_images else MCP_MAX_TOTAL_MODEL_IMAGES,
                    )

                # Close provisional cards not resolved by execution/no-op handling.
                for _pid, _pname in provisional_started_tool_calls.items():
                    if _pid not in resolved_provisional_tool_call_ids:
                        resolved_provisional_tool_call_ids.add(_pid)
                        yield {
                            "type": "tool_end",
                            "tool_name": _pname,
                            "tool_call_id": _pid,
                            "result": "",
                            "provenance": provisional_tool_provenance(_pname),
                        }

                # No call in the batch ran (denied, duplicate, capped), so nothing was waiting on it.
                if _pending_context_usage is not None:
                    yield _pending_context_usage
                    _pending_context_usage = None

                yield {"type": "status", "text": ""}
                if tool_controller.force_final_answer or not tool_controller.has_active_tools():
                    _append_budget_exhausted_nudge = False
                    break
                # Only real tool turns use the cap, so reserved re-prompt slots never add rounds (GGUF parity).
                if _turn_executed_real_tool:
                    _tool_iters_done += 1
                    if _browser_turns:
                        _post_tool_reprompts = 0
                    if _tool_iters_done >= max_tool_iterations:
                        break
                continue

            except _LlamaStreamCancelled:
                _held = _cancelled_hold_text()
                if _held:
                    yield {"type": "content", "text": _held}
                return
            except httpx.ConnectError:
                for _pid, _pname in provisional_started_tool_calls.items():
                    if _pid not in resolved_provisional_tool_call_ids:
                        resolved_provisional_tool_call_ids.add(_pid)
                        yield {
                            "type": "tool_end",
                            "tool_name": _pname,
                            "tool_call_id": _pid,
                            "result": "Error: lost connection to llama-server before the tool call completed.",
                            "provenance": provisional_tool_provenance(_pname),
                        }
                raise RuntimeError("Lost connection to llama-server")
            except Exception as e:
                if cancel_event is not None and cancel_event.is_set():
                    return
                for _pid, _pname in provisional_started_tool_calls.items():
                    if _pid not in resolved_provisional_tool_call_ids:
                        resolved_provisional_tool_call_ids.add(_pid)
                        yield {
                            "type": "tool_end",
                            "tool_name": _pname,
                            "tool_call_id": _pid,
                            "result": "Error: the tool call was interrupted before it completed.",
                            "provenance": provisional_tool_provenance(_pname),
                        }
                raise

        # ── Tool iteration cap reached -- synthesize final answer ──
        # LFM2 / LFM2.5 write a call as content under tool_choice "none" (#18802): ban its opener on this pass.
        _final_opener_id = self._final_pass_call_opener_id() if _last_sent_tools else None
        # Cap reached with no final text: nudge the final streaming pass to answer rather than request tools.
        if max_tool_iterations > 0 and _append_budget_exhausted_nudge:
            # Banned opener: nudge as a user turn; in the tool result LFM writes almost nothing.
            if _final_opener_id is not None or not _attach_internal_feedback_to_tool_result(
                BUDGET_EXHAUSTED_NUDGE
            ):
                # Ride the trailing user turn (over-cap notice or promoted image): two in a row break Gemma.
                if conversation[-1].get("role") == "user":
                    conversation[-1] = {
                        **conversation[-1],
                        "content": with_appended_text(
                            conversation[-1]["content"], f"\n\n{BUDGET_EXHAUSTED_NUDGE}"
                        ),
                    }
                else:
                    conversation.append({"role": "user", "content": BUDGET_EXHAUSTED_NUDGE})

        while _model_note_events:
            yield _model_note_events.pop(0)
        yield {"type": "status", "text": ""}

        # Final streaming pass with the full conversation context.
        _final_tools = _last_sent_tools
        from core.inference.chat_template_helpers import neutralize_control_markup_in_messages

        _reasoning_kw = _with_template_extras(
            self._request_reasoning_kwargs(enable_thinking, reasoning_effort, preserve_thinking),
            chat_template_kwargs,
        )
        _final_max_tokens = (
            max_tokens
            if max_tokens is not None
            else (self._effective_context_length or _DEFAULT_MAX_TOKENS_FLOOR)
        )
        _final_preflight_context_length = None
        _final_preflight_succeeded = False
        if context_overflow == "truncate_oldest" and self._effective_context_length:
            _final_preflight_context_length = self._effective_context_length
            try:
                _before_final_fit = conversation
                # Withheld, not `tools`: this is the synthesised final answer and
                # `stream_payload` below sends tool_choice "none", so the request's
                # catalogue answers a question it does not pose and would let a NEW epoch
                # start on the one pass that can never call `search_conversation`.
                # Replaying an epoch already in force is unaffected.
                _final_can_reset = _can_reset_epoch(
                    thread_id, _backend_supports_tools(self), tools_withheld = True
                )
                _final_sticky, _final_sticky_is_checkpoint, _ = (
                    (0, True, False)
                    if _sticky_boundary_applied
                    else _sticky_compaction_details(
                        thread_id,
                        _request_branch,
                        context_policy = context_policy,
                        can_reset = _final_can_reset,
                        compaction_headroom_ratio = compaction_headroom_ratio,
                    )
                )
                conversation, truncation = _fit_with_instruction_pins(
                    conversation,
                    on_compacting = _compaction_reporter(perf_callback),
                    context_length = self._effective_context_length,
                    max_tokens = _final_max_tokens,
                    count_tokens = lambda fitted: self.count_chat_tokens(
                        neutralize_control_markup_in_messages(
                            self._countable_messages(fitted), None, self.markup_profile
                        ),
                        None,
                        _final_tools,
                        strict = True,
                        chat_template_kwargs = _reasoning_kw,
                        should_abort = lambda: bool(cancel_event and cancel_event.is_set()),
                    ),
                    estimate_message = self._estimate_countable_message,
                    anchor_ids = _rolling_anchor_ids,
                    checkpoint_source = _request_branch,
                    keeps_boundary = _loop_cut or _keeps_compaction_boundary(thread_id),
                    can_reset = _final_can_reset,
                    reserve_tokens = _conversation_recall_reserve(thread_id),
                    sticky_dropped = _final_sticky,
                    sticky_is_checkpoint = _final_sticky_is_checkpoint,
                    **_compaction_fit_kwargs(context_policy, compaction_headroom_ratio),
                )
                _sticky_boundary_applied = True
                if truncation:
                    _recalled = _archive_and_recall(
                        conversation,
                        _before_final_fit,
                        branch_messages = _extend_live_branch(_before_final_fit),
                        # The budget nudge and loop notices are user turns; search for the user's question.
                        query_messages = _request_branch,
                        thread_id = thread_id,
                        # Inline: under tool_choice "none" a forged tool role breaks strict templates.
                        style = "inline",
                        # Checkpoint mode recalls once, on the reset turn; rolling mode recalls on every turn that evicted.
                        force_recall = bool(truncation.get("checkpoint_started", True)),
                        # A rescued refusal may evict messages; archive them without recall.
                        recall_done = _conversation_recall_done or not truncation["fits"],
                        # The synthesized final answer never returns to the prompt.
                        recall_budget_tokens = _retrieval_budget(
                            self._effective_context_length,
                            max_tokens,
                            truncation.get("prompt_tokens_after") or 0,
                        ),
                        count_tokens = lambda fitted: self.count_chat_tokens(
                            neutralize_control_markup_in_messages(
                                self._countable_messages(fitted),
                                None,
                                self.markup_profile,
                            ),
                            None,
                            _final_tools,
                            strict = True,
                            chat_template_kwargs = _reasoning_kw,
                        ),
                        cancel_check = lambda: bool(cancel_event and cancel_event.is_set()),
                        background = True,
                    )
                    conversation = _recalled["conversation"]
                    truncation = {**truncation, **_recalled["counts"]}
                    if _recalled["recalled"]:
                        _conversation_recall_done = True
                        for _message in _recalled["anchored"]:
                            _rolling_anchor_ids.add(id(_message))
                        for _ev in _recalled["events"]:
                            yield _ev
                if truncation and _records_boundary(truncation):
                    truncation = {
                        **truncation,
                        **_boundary_metadata(
                            conversation, _request_branch, compaction_headroom_ratio
                        ),
                    }
                # Re-cost here, not at the breaks: results and nudges appended after the last re-cost left the pool unaware of this final pass, the largest request.
                if truncation:
                    yield {"type": "context_truncated", **truncation}
                _final_preflight_succeeded = True
            except Exception as exc:
                logger.warning("Could not preflight the rolling context window: %s", exc)

        # Continuations for the final pass: it runs after the loop breaks, so the tool loop continuation never reaches a turn cut off mid-answer.
        if on_conversation_grew is not None:
            try:
                on_conversation_grew(conversation)
            except Exception:  # accounting must never break a run in progress
                logger.debug("tool loop final recost failed", exc_info = True)

        stream_payload = {
            "messages": _sendable(conversation, None),
            "stream": True,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k if top_k >= 0 else 0,
            "min_p": min_p,
            "repeat_penalty": repetition_penalty,
            "presence_penalty": presence_penalty,
            "frequency_penalty": frequency_penalty,
        }
        if logit_bias:
            stream_payload["logit_bias"] = logit_bias
        if _final_tools:
            stream_payload["tools"] = llama_grammar_tools(_final_tools)
            stream_payload["tool_choice"] = "none"
            if _final_opener_id is not None:
                stream_payload["logit_bias"] = _with_banned_token(logit_bias, _final_opener_id)
        if _reasoning_kw is not None:
            stream_payload["chat_template_kwargs"] = _reasoning_kw
        _budget = self._window_thinking_budget(
            conversation,
            _final_tools,
            _final_max_tokens,
            thinking_budget_tokens,
            enable_thinking,
            _reasoning_kw,
            cancel_event = cancel_event,
        )
        if _budget is not None:
            stream_payload["thinking_budget_tokens"] = _budget
        stream_payload["max_tokens"] = _final_max_tokens
        answer_stops = self._answer_stops(stop, enable_thinking)
        if answer_stops is not None:
            stream_payload["timings_per_token"] = True
        elif stop:
            stream_payload["stop"] = stop
            _report_stopping_word(stream_payload)
        _apply_seeded_llama_request(stream_payload, seed, reuse_prompt_cache = _prompt_sent)
        stream_payload["stream_options"] = {"include_usage": True}

        # Progress events feed the first-token deadline; timings stay opt-in.
        stream_payload["return_progress"] = True
        if _perf_callback_wants_timings(perf_callback):
            stream_payload["timings_per_token"] = True

        _final_respawn_truncations: list[dict] = []
        # Messages appended to the payload but absent from `conversation`.
        _refit_tail: list = []
        _refit_tail_merged = False

        def _record_refit_tail(committed: list, appended: list, merged: bool) -> None:
            """Track appended messages that a respawn refit must replay."""
            nonlocal _refit_tail, _refit_tail_merged
            _live = {id(_message) for _message in committed}
            _new = [_message for _message in appended if id(_message) in _live]
            if len(_new) != len(appended):
                # An eviction split the tail, so fall back to `conversation` alone.
                _refit_tail = []
                _refit_tail_merged = False
                return
            if not merged:
                _refit_tail = _refit_tail + _new
            elif _refit_tail:
                _refit_tail = _refit_tail[:-1] + _new
            else:
                _refit_tail = _new
                _refit_tail_merged = True

        def _refit_final_after_respawn() -> None:
            nonlocal conversation
            _before_respawn_fit = conversation
            if (
                _final_preflight_context_length is None
                or not self._effective_context_length
                or (
                    _final_preflight_succeeded
                    and _final_preflight_context_length == self._effective_context_length
                )
            ):
                return
            if max_tokens is None:
                stream_payload["max_tokens"] = self._effective_context_length
            try:
                conversation, truncation = _fit_with_instruction_pins(
                    conversation,
                    on_compacting = _compaction_reporter(perf_callback),
                    context_length = self._effective_context_length,
                    max_tokens = max_tokens,
                    count_tokens = lambda fitted: self.count_chat_tokens(
                        neutralize_control_markup_in_messages(
                            self._countable_messages(fitted), None, self.markup_profile
                        ),
                        None,
                        _final_tools,
                        strict = True,
                        chat_template_kwargs = _reasoning_kw,
                        should_abort = lambda: bool(cancel_event and cancel_event.is_set()),
                    ),
                    estimate_message = self._estimate_countable_message,
                    anchor_ids = _rolling_anchor_ids,
                    checkpoint_source = _request_branch,
                    keeps_boundary = _loop_cut or _keeps_compaction_boundary(thread_id),
                    can_reset = _can_reset_epoch(
                        thread_id,
                        _backend_supports_tools(self),
                        # The final pass again, so again tool_choice is "none".
                        tools_withheld = True,
                    ),
                    **_compaction_fit_kwargs(context_policy, compaction_headroom_ratio),
                )
                if truncation:
                    # Archive only; see the iteration respawn refit above.
                    truncation.update(
                        _archive_and_recall(
                            conversation,
                            _before_respawn_fit,
                            thread_id = thread_id,
                            style = "inline",
                            recall_done = True,
                            branch_messages = _extend_live_branch(conversation),
                            cancel_check = lambda: bool(cancel_event and cancel_event.is_set()),
                            background = True,
                        )["counts"]
                    )
                # Recorded, not only forwarded, for the same reason as the iteration refit above.
                from core.inference import context_refusal  # noqa: PLC0415

                context_refusal.record_fit(truncation)
                # Copy because neutralization may return `conversation` itself.
                _refit_messages = list(_sendable(conversation, None))
                if _refit_tail:
                    if _refit_tail_merged and trailing_assistant_text(_refit_messages) is not None:
                        _refit_messages[-1:] = _refit_tail
                    else:
                        _refit_messages.extend(_refit_tail)
                stream_payload["messages"] = _refit_messages
                if _refit_tail:
                    _refit_continue = bool(stream_payload.get("continue_final_message"))
                    if not _continuation_would_be_served(
                        stream_payload["messages"], _refit_continue
                    ):
                        # Protect the current user turn and its recovery tail.
                        _refit_protect = {id(_message) for _message in _refit_tail}
                        for _message in reversed(
                            _refit_messages[: len(_refit_messages) - len(_refit_tail)]
                        ):
                            _refit_protect.add(id(_message))
                            if _message.get("role") == "user":
                                break
                        _refit_evicted = _evict_until_it_fits(
                            stream_payload["messages"],
                            _final_tools,
                            stream_payload.get("chat_template_kwargs"),
                            _refit_continue,
                            _refit_protect,
                        )
                        if _refit_evicted is not None:
                            # Nothing else is safe to evict.
                            stream_payload["messages"] = tool_controller.messages_to_send(
                                _refit_evicted
                            )
                if truncation:
                    if _records_boundary(truncation):
                        truncation.update(
                            _boundary_metadata(
                                conversation, _request_branch, compaction_headroom_ratio
                            )
                        )
                    _final_respawn_truncations.append(truncation)
            except Exception as exc:
                logger.warning("Could not refit rolling context after respawn: %s", exc)
                raise

        cumulative = ""
        _last_emitted = ""
        in_thinking = False
        has_content_tokens = False
        reasoning_text = ""
        # Track content separately to preserve literal `</think>` in the answer.
        answer_text = ""
        _prov_entry = _lead_wrap = None
        _final_reasoning_started_at: Optional[float] = None
        _final_reasoning_summary_emitted = False
        _metadata_usage = None
        _metadata_timings = None
        _metadata_finish_reason = None
        _stream_done = False

        # A caller cap yields only its remainder, never a fresh one, so continuations cannot exceed the limit; None when unset or the whole window.
        _final_length_continuations = 0
        _continue_final = False
        _final_replayed_chars = 0
        _final_call_retried = False

        def _remaining_output_budget() -> "Optional[int]":
            """What is left of a cap the CALLER set, or None when they set none.

            `finish_reason: "length"` does not say which wall was hit. A caller asking for
            at most 100 completion tokens gets it at their own cap, and continuing twice
            more returned roughly 300 -- over the limit the API promised, for latency and
            tokens nobody asked for. Only the context wall deserves a continuation, and a
            caller who set a cap gets the remainder of it rather than a fresh one.

            None means no explicit cap: `max_tokens` unset, or set to the whole window,
            which is what the backend substitutes for "Max" and is indistinguishable from
            unset. There the length stop IS the context wall, which is the case this
            continuation exists for.
            """
            if max_tokens is None:
                return None
            window = self._effective_context_length or 0
            if window and max_tokens >= window:
                return None
            # Whether the continuation fits once the partial is appended, so a reopen is not rejected before any token; an uncountable prompt fails open.
            _this_attempt = (
                _backfill_usage_from_timings(_metadata_usage, _metadata_timings) or {}
            ).get("completion_tokens", 0) or int(stream_payload.get("max_tokens") or 0)
            return max(0, max_tokens - _accumulated_completion_tokens - _this_attempt)

        def _continuation_would_be_served(
            candidate_messages,
            continue_flag: bool,
            reasoning_kw = _UNSET,
        ) -> bool:
            """Whether it fits once the partial is appended; an uncountable prompt fails open."""
            if not self._effective_context_length:
                return True
            try:
                _tokens = self.count_chat_tokens(
                    self._countable_messages(candidate_messages),
                    None,
                    _final_tools,
                    strict = True,
                    chat_template_kwargs = (
                        stream_payload.get("chat_template_kwargs")
                        if reasoning_kw is _UNSET
                        else reasoning_kw
                    ),
                    continue_final_message = continue_flag,
                )
            except Exception:
                logger.debug("final continuation: prompt count failed", exc_info = True)
                return True
            # Not turn_is_servable: that reserves room for a tool-result notice.
            _floor = _reply_floor(self._effective_context_length)
            if _tokens + _floor <= self._effective_context_length:
                return True
            logger.info(
                "Final continuation would not be served (%d tokens of a %d-token "
                "window); keeping the partial answer instead",
                _tokens,
                self._effective_context_length,
            )
            return False

        # Per-attempt mark: emitted state is cumulative across continuations.
        _attempt_started_at = ""
        while True:
            try:
                with self._open_chat_stream_with_respawn_retry(
                    stream_payload,
                    cancel_event,
                    on_respawn = _refit_final_after_respawn,
                ) as (
                    response,
                    first_token_deadline,
                ):
                    for truncation in _final_respawn_truncations:
                        yield {"type": "context_truncated", **truncation}
                    buffer = ""
                    if not stream_payload.get("continue_final_message"):
                        promote_reasoning_only = _caller_promote_reasoning_only
                    chunks = self._iter_text_cancellable(
                        response,
                        cancel_event,
                        first_token_deadline = first_token_deadline,
                    )
                    if self._repair_marco_reasoning(stream_payload):
                        chunks = repair_marco_reasoning_stream(chunks)
                    for raw_chunk in chunks:
                        buffer += raw_chunk
                        while "\n" in buffer:
                            line, buffer = buffer.split("\n", 1)
                            line = line.strip()

                            if not line:
                                continue
                            if (
                                line == "data: [DONE]"
                                and answer_stops is not None
                                and answer_stops.held
                            ):
                                buffer = f"{_answer_stops_release(answer_stops)}\n{line}\n{buffer}"
                                continue
                            if line == "data: [DONE]":
                                if in_thinking:
                                    if (
                                        _final_reasoning_started_at is not None
                                        and not _final_reasoning_summary_emitted
                                    ):
                                        _final_reasoning_summary_emitted = True
                                        yield _reasoning_summary_event(_final_reasoning_started_at)
                                    if has_content_tokens:
                                        cumulative += "</think>"
                                        _prov_entry = None
                                        yield {
                                            "type": "content",
                                            "text": _strip_tool_markup(cumulative, final = True),
                                        }
                                    else:
                                        cumulative = _finalize_reasoning_only_cumulative(
                                            cumulative,
                                            reasoning_text,
                                            _metadata_finish_reason,
                                            promote_reasoning_only,
                                        )
                                        # Clear it, or the retry closes the block twice and shows a stray tag.
                                        in_thinking = False
                                        _prov_entry = None
                                        yield {"type": "content", "text": cumulative}
                                _stream_done = True
                                break  # exit inner while
                            if not line.startswith("data:"):
                                continue

                            try:
                                chunk_data = json.loads(line[5:])
                                if not isinstance(chunk_data, dict):
                                    continue
                                if chunk_data.get("type") == "marco_reasoning_only":
                                    promote_reasoning_only = False

                                _report_live_llama_timings(perf_callback, chunk_data)
                                _chunk_timings = chunk_data.get("timings")
                                if _chunk_timings:
                                    _metadata_timings = _chunk_timings
                                _chunk_usage = chunk_data.get("usage")
                                if _chunk_usage:
                                    _metadata_usage = _chunk_usage
                                if "__verbose" in chunk_data:
                                    _stop_sequence = stopping_word_from_chunk(chunk_data)
                                # See the note on the first stream loop.
                                _stream_error = stream_error_from_chunk(chunk_data)
                                if _stream_error is not None:
                                    raise _stream_error
                                choices = chunk_data.get("choices", [])
                                if choices:
                                    delta = choices[0].get("delta", {})
                                    _fr = choices[0].get("finish_reason")
                                    if _fr:
                                        _metadata_finish_reason = _fr

                                    reasoning = delta.get("reasoning_content", "")
                                    if reasoning:
                                        if _final_reasoning_started_at is None:
                                            _final_reasoning_started_at = time.monotonic()
                                        reasoning_text += reasoning
                                        _loop_reasoning.append(reasoning)
                                        if not in_thinking:
                                            if reasoning_provenance is not None and not cumulative:
                                                reasoning_provenance["wrapped"] = (
                                                    reasoning_provenance.get("wrapped", 0) + 1
                                                )
                                                _prov_entry = _lead_wrap = {"len": 0}
                                                reasoning_provenance.setdefault("wraps", []).append(
                                                    _prov_entry
                                                )
                                            elif reasoning_provenance is not None:
                                                _prov_entry = {"len": 0, "at": len(cumulative)}
                                                reasoning_provenance.setdefault("later", []).append(
                                                    _prov_entry
                                                )
                                            cumulative += "<think>"
                                            in_thinking = True
                                        cumulative += reasoning
                                        if _prov_entry is not None:
                                            _prov_entry["len"] += len(reasoning)
                                        yield {"type": "content", "text": cumulative}

                                    token = delta.get("content", "")
                                    if (
                                        token
                                        and answer_stops is not None
                                        and not chunk_data.get(_ANSWER_STOPS_RELEASED)
                                    ):
                                        token = answer_stops.feed(token)
                                        if answer_stops.hit is not None:
                                            _metadata_finish_reason = "stop"
                                            _stop_sequence = answer_stops.hit
                                            _metadata_usage = usage_at_answer_stop(
                                                _metadata_usage, _metadata_timings
                                            )
                                            buffer = "data: [DONE]\n"
                                    if token:
                                        if (
                                            _final_reasoning_started_at is not None
                                            and not _final_reasoning_summary_emitted
                                        ):
                                            _final_reasoning_summary_emitted = True
                                            yield _reasoning_summary_event(
                                                _final_reasoning_started_at
                                            )
                                        has_content_tokens = True
                                        answer_text += token
                                        if in_thinking:
                                            cumulative += "</think>"
                                            in_thinking = False
                                            _prov_entry = None
                                        cumulative += token
                                        _span = _lead_think_span(cumulative)
                                        cleaned = (
                                            cumulative[:_span]
                                            + _final_answer_stripper.strip(cumulative[_span:])
                                            if auto_heal_tool_calls
                                            else cumulative
                                        )
                                        if auto_heal_tool_calls:
                                            cleaned = _final_answer_visible(cleaned, answer_text)
                                        if cleaned is not None and len(cleaned) > len(
                                            _last_emitted
                                        ):
                                            _last_emitted = cleaned
                                            yield {"type": "content", "text": cleaned}
                            except json.JSONDecodeError:
                                logger.debug(f"Skipping malformed SSE line: {line[:100]}")
                        if _stream_done:
                            break  # exit outer for
                    if auto_heal_tool_calls and has_content_tokens and not in_thinking:
                        # Release an answer still held as a possible bare-JSON call.
                        _span = _lead_think_span(cumulative)
                        _flushed = _final_answer_visible(
                            cumulative[:_span] + _final_answer_stripper.strip(cumulative[_span:]),
                            answer_text,
                            at_end = True,
                        )
                        if len(_flushed) > len(_last_emitted):
                            _last_emitted = _flushed
                            yield {"type": "content", "text": _flushed}
                    # Commit the candidate only once another stream runs, so usage is not double counted; replay only new text, or the fragment is repeated.
                    _shown_this_attempt = _last_emitted[len(_attempt_started_at) :]
                    if (
                        _metadata_finish_reason == "length"
                        and has_content_tokens
                        and _shown_this_attempt.strip()
                        and _final_length_continuations < _MAX_LENGTH_CONTINUATIONS
                        and not is_repetition_dominated(_last_emitted)
                    ):
                        from core.inference.chat_template_helpers import (  # noqa: PLC0415
                            append_assistant_turn as _append_assistant_turn,
                        )

                        _final_length_continuations += 1
                        logger.info(
                            "Final answer cut off at %d chars; continuing %d/%d",
                            len(_last_emitted),
                            _final_length_continuations,
                            _MAX_LENGTH_CONTINUATIONS,
                        )
                        # Neutralize the replayed text before it is counted, so delimiters are not read back as chat structure and the count matches the payload.
                        _candidate_messages = list(stream_payload["messages"])
                        _merged_f = trailing_assistant_text(_candidate_messages) is not None
                        _append_assistant_turn(
                            _candidate_messages,
                            {
                                "role": "assistant",
                                "content": _last_emitted[_final_replayed_chars:],
                            },
                            continue_final_message = True,
                        )
                        # Neutralize the model's replayed text so delimiters aren't read as chat structure.
                        _candidate_messages = neutralize_control_markup_in_messages(
                            _candidate_messages, None, self.markup_profile
                        )
                        _continuation_tail = _candidate_messages[-1:]
                        _next_cap = _remaining_output_budget()
                        _served = _next_cap != 0 and _continuation_would_be_served(
                            _candidate_messages, True
                        )
                        if _next_cap != 0 and not _served:
                            # As the in-loop path: last decision of the turn, so one eviction short still gets that eviction.
                            _evicted_f = _evict_until_it_fits(
                                _candidate_messages,
                                _final_tools,
                                stream_payload.get("chat_template_kwargs"),
                                True,
                            )
                            if _evicted_f is not None and _continuation_would_be_served(
                                _evicted_f, True
                            ):
                                _candidate_messages = _evicted_f
                                _served = True
                        if _served:
                            stream_payload["messages"] = tool_controller.messages_to_send(
                                _candidate_messages
                            )
                            _record_refit_tail(_candidate_messages, _continuation_tail, _merged_f)
                            _final_replayed_chars = len(_last_emitted)
                            stream_payload["continue_final_message"] = True
                            stream_payload["add_generation_prompt"] = False
                            if _next_cap is not None:
                                stream_payload["max_tokens"] = _next_cap
                            # Folded in only now, else the reported usage counts just the last fragment.
                            _fu_f = (
                                _backfill_usage_from_timings(_metadata_usage, _metadata_timings)
                                or {}
                            )
                            _accumulated_completion_tokens += _fu_f.get("completion_tokens", 0)
                            _it_f = _metadata_timings or {}
                            _accumulated_predicted_ms += _it_f.get("predicted_ms", 0)
                            _accumulated_predicted_n += _it_f.get("predicted_n", 0)
                            _stream_done = False
                            _metadata_finish_reason = None
                            # Reset per attempt so the next one is not charged twice.
                            _metadata_usage = None
                            _metadata_timings = None
                            # Next attempt starts from what is on screen now, so a continuation with nothing new is judged alone.
                            _attempt_started_at = _last_emitted
                            _continue_final = True
                            # No blank status: it resets the route cursor and the partial would be sent twice.
                            yield {
                                "type": "status",
                                "text": _CONTINUE_TRUNCATED_ANSWER_STATUS,
                            }
                        else:
                            _meta = _build_metadata_event(
                                _metadata_usage, _metadata_timings, _metadata_finish_reason
                            )
                            if _meta is not None:
                                yield _meta
                    elif (
                        _metadata_finish_reason == "length"
                        and not _shown_this_attempt.strip()
                        and reasoning_text.strip()
                    ):
                        # Reasoning-only stop after the loop broke; would render empty otherwise.
                        if _final_length_continuations < _MAX_LENGTH_CONTINUATIONS:
                            from core.inference.chat_template_helpers import (  # noqa: PLC0415
                                append_assistant_turn as _append_assistant_turn,
                            )

                            _final_length_continuations += 1
                            logger.info(
                                "Final pass ended inside its reasoning (%d chars); "
                                "continuing %d/%d with thinking off",
                                len(reasoning_text),
                                _final_length_continuations,
                                _MAX_LENGTH_CONTINUATIONS,
                            )
                            # Build the candidate first; commit only if it will run, else payload and usage are double-counted.
                            _candidate_r = list(stream_payload["messages"])
                            _merged_r = (
                                bool(stream_payload.get("continue_final_message"))
                                and trailing_assistant_text(_candidate_r) is not None
                            )
                            _append_assistant_turn(
                                _candidate_r,
                                {
                                    "role": "assistant",
                                    "content": _unfinished_thought_progress(reasoning_text),
                                },
                                continue_final_message = bool(
                                    stream_payload.get("continue_final_message")
                                ),
                            )
                            _candidate_r.append(
                                {"role": "user", "content": _continue_after_length_message()}
                            )
                            # Neutralize: the progress note quotes the model's reasoning.
                            _candidate_r = neutralize_control_markup_in_messages(
                                _candidate_r, None, self.markup_profile
                            )
                            # Admit with thinking-off kwargs, matching the request actually sent.
                            _off_kw = _with_template_extras(
                                self._request_reasoning_kwargs(False, None, preserve_thinking),
                                chat_template_kwargs,
                            )
                            _next_cap_r = _remaining_output_budget()
                            # Protect the current user turn and recovery tail.
                            _recovery_tail = _candidate_r[-2:]
                            _recovery_protect = {id(_message) for _message in _recovery_tail}
                            for _message in reversed(_candidate_r[:-2]):
                                _recovery_protect.add(id(_message))
                                if _message.get("role") == "user":
                                    break
                            _served_r = _next_cap_r != 0 and _continuation_would_be_served(
                                _candidate_r, False, _off_kw
                            )
                            if _next_cap_r != 0 and not _served_r:
                                _evicted_r = _evict_until_it_fits(
                                    _candidate_r, _final_tools, _off_kw, False, _recovery_protect
                                )
                                if _evicted_r is not None and _continuation_would_be_served(
                                    _evicted_r, False, _off_kw
                                ):
                                    _candidate_r = _evicted_r
                                    _served_r = True
                            if _served_r:
                                stream_payload["messages"] = tool_controller.messages_to_send(
                                    _candidate_r
                                )
                                # Preserve both recovery messages across a respawn.
                                _record_refit_tail(_candidate_r, _recovery_tail, _merged_r)
                                # User-ended recovery invalidates continuation flags.
                                stream_payload.pop("continue_final_message", None)
                                stream_payload.pop("add_generation_prompt", None)
                                if _next_cap_r is not None:
                                    stream_payload["max_tokens"] = _next_cap_r
                                if _off_kw is not None:
                                    stream_payload["chat_template_kwargs"] = _off_kw
                                else:
                                    stream_payload.pop("chat_template_kwargs", None)
                                _fu_r = (
                                    _backfill_usage_from_timings(_metadata_usage, _metadata_timings)
                                    or {}
                                )
                                _accumulated_completion_tokens += _fu_r.get("completion_tokens", 0)
                                _it_r = _metadata_timings or {}
                                _accumulated_predicted_ms += _it_r.get("predicted_ms", 0)
                                _accumulated_predicted_n += _it_r.get("predicted_n", 0)
                                _stream_done = False
                                _metadata_finish_reason = None
                                # Reset per attempt so the next one is not charged twice.
                                _metadata_usage = None
                                _metadata_timings = None
                                # Next attempt starts from what is on screen now, so a continuation with nothing new is judged alone.
                                _attempt_started_at = _last_emitted
                                _continue_final = True
                                # No blank status here: it would replay what was already streamed.
                                yield {
                                    "type": "status",
                                    "text": _CONTINUE_AFTER_LENGTH_STATUS,
                                }
                            else:
                                yield {"type": "status", "text": ""}
                                # Content events are cumulative: don't overwrite an answer already shown.
                                if not _last_emitted.strip():
                                    yield {
                                        "type": "content",
                                        # Allowance spent with nothing shown: say so, since an empty message is not actionable; re-read the cap, as the last attempt may have hit Max Tokens.
                                        "text": (
                                            _reasoning_cap_spent_message(max_tokens)
                                            if _next_cap_r == 0
                                            else _thinking_exhausted_message(
                                                self._effective_context_length
                                            )
                                        ),
                                    }
                                _meta = _build_metadata_event(
                                    _metadata_usage,
                                    _metadata_timings,
                                    _metadata_finish_reason,
                                )
                                if _meta is not None:
                                    yield _meta
                        else:
                            # Allowance spent with nothing shown: say so. Re-read the cap here.
                            _cap_left_g = _remaining_output_budget()
                            yield {"type": "status", "text": ""}
                            # Content is cumulative: this must not overwrite an answer an earlier attempt already showed.
                            if not _last_emitted.strip():
                                yield {
                                    "type": "content",
                                    "text": (
                                        _reasoning_cap_spent_message(max_tokens)
                                        if _cap_left_g == 0
                                        else _thinking_exhausted_message(
                                            self._effective_context_length
                                        )
                                    ),
                                }
                            _meta = _build_metadata_event(
                                _metadata_usage, _metadata_timings, _metadata_finish_reason
                            )
                            if _meta is not None:
                                yield _meta
                    elif (
                        auto_heal_tool_calls
                        and not _final_call_retried
                        and stream_payload.get("tools")
                        # A continuation prefill would ask the retry to finish the call.
                        and not stream_payload.get("continue_final_message")
                        and _metadata_finish_reason != "length"
                        and _answer_is_call_only(answer_text)
                        and _remaining_output_budget() != 0
                    ):
                        # The answer was only a stripped tool call despite tool_choice "none" (#18802): re-ask once with no tools in the prompt.
                        _final_call_retried = True
                        logger.info("Final answer was only a tool call; retrying without tools")
                        stream_payload.pop("tools", None)
                        stream_payload.pop("tool_choice", None)
                        # Appended to the last turn, not a new one: Ministral counts a user turn after a tool result as two in a row.
                        _last_t = (
                            stream_payload["messages"][-1] if stream_payload["messages"] else None
                        )
                        # A synthetic image turn must stay image-only, or the Ministral alternation fix skips it.
                        if (
                            _last_t is not None
                            and _last_t.get("role") in ("tool", "user")
                            and not mcp_is_synthetic_image_turn(_last_t)
                        ):

                            def _noted(message):
                                return {
                                    **message,
                                    "content": with_appended_text(
                                        message["content"], f"\n\n{_FINAL_ANSWER_RETRY_NUDGE}"
                                    ),
                                }

                            stream_payload["messages"] = [
                                *stream_payload["messages"][:-1],
                                _noted(_last_t),
                            ]
                            # A respawn refit rebuilds from these, so the note must live there too.
                            if _refit_tail:
                                _refit_tail = [*_refit_tail[:-1], _noted(_refit_tail[-1])]
                            elif conversation and conversation[-1].get("role") == _last_t["role"]:
                                conversation[-1] = _noted(conversation[-1])
                        # Admission and respawn refits must count the request actually sent.
                        _final_tools = None
                        _next_cap_t = _remaining_output_budget()
                        if _next_cap_t is not None:
                            stream_payload["max_tokens"] = _next_cap_t
                        _fu_t = (
                            _backfill_usage_from_timings(_metadata_usage, _metadata_timings) or {}
                        )
                        _accumulated_completion_tokens += _fu_t.get("completion_tokens", 0)
                        _it_t = _metadata_timings or {}
                        _accumulated_predicted_ms += _it_t.get("predicted_ms", 0)
                        _accumulated_predicted_n += _it_t.get("predicted_n", 0)
                        _stream_done = False
                        _metadata_finish_reason = None
                        _metadata_usage = None
                        _metadata_timings = None
                        # A fresh pass, as after a tool round: rewinding the shown text in place desyncs the route cursor.
                        cumulative = _last_emitted = _attempt_started_at = ""
                        answer_text = reasoning_text = ""
                        in_thinking = has_content_tokens = False
                        _prov_entry = _lead_wrap = _final_reasoning_started_at = None
                        _final_reasoning_summary_emitted = False
                        _final_answer_stripper.reset()
                        _continue_final = True
                        yield {"type": "status", "text": "", "new_pass": True}
                    else:
                        if _answer_is_call_only(answer_text):
                            # Call-only and not retried (or retried again): an empty bubble is not actionable.
                            # Its own segment: the shown snapshot may still hold an unclosed call that would swallow it.
                            yield {"type": "status", "text": "", "new_pass": True}
                            _last_emitted = _FINAL_ANSWER_TOOL_LIMIT_MESSAGE
                            yield {"type": "content", "text": _last_emitted}
                        _cut = _quote_cut_event(
                            reasoning_text,
                            answer_text,
                            _metadata_finish_reason,
                            promote_reasoning_only,
                        )
                        if _cut is not None:
                            yield _cut
                        _meta = _build_metadata_event(
                            _metadata_usage, _metadata_timings, _metadata_finish_reason
                        )
                        if _meta is not None:
                            yield _meta

                if _continue_final:
                    _continue_final = False
                    continue
                break

            except _LlamaStreamCancelled:
                # Strict callers raise, others get 0; should_abort is polled between the two calls; prefer_native tries /v1/chat/completions/input_tokens first.
                return
            except httpx.ConnectError:
                raise RuntimeError("Lost connection to llama-server")
            except Exception as e:
                if cancel_event is not None and cancel_event.is_set():
                    return
                raise
