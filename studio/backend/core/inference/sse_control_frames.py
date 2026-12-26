# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Strips control frames so providers cannot forge tool cards or provenance."""

from __future__ import annotations

import json
from typing import Any

from core.inference.tool_call_parser import NUDGE_TOOL_CALLS_STATUS

# Clients paint UI from these, so only this server may send them.
_CONTROL_TYPES = frozenset(
    {
        "tool_start",
        "tool_end",
        "tool_output",
        "tool_args",
        "tool_status",
        "tool_model_note",
        "tool_approved",
        "skill_load",
        "diffusion_frame",
        "reasoning_summary",
        "context_usage",
        "generation_progress",
        "admission_status",
    }
)

_CONTROL_KEYS = (
    "_toolEvent",
    "_toolStatus",
    "_diffusionFrame",
    "_reasoningDurationMs",
    "_contextUsage",
    "_generationProgress",
    "_admissionStatus",
    "_mcp_provenance",
    "quote_cut",
    "repeating",
)

_SUBSTANTIVE_KEYS = ("choices", "usage", "error")


def is_sse_error(error: Any) -> bool:
    return isinstance(error, dict) or bool(error)


def _reasoning_details_text(delta: dict[str, Any]) -> str:
    details = delta.get("reasoning_details")
    if not isinstance(details, list):
        return ""
    return "".join(
        part["text"]
        for part in details
        if isinstance(part, dict) and isinstance(part.get("text"), str)
    )


def delta_reasoning_text(delta: dict[str, Any]) -> str:
    """The thought in one relayed delta; OpenRouter sends it only in reasoning_details."""
    thought = delta.get("reasoning_content")
    thought = thought if isinstance(thought, str) else ""
    return thought if thought.strip() else _reasoning_details_text(delta) or thought


def _normalize_reasoning_deltas(payload: dict[str, Any]) -> bool:
    choices = payload.get("choices")
    if not isinstance(choices, list):
        return False
    changed = False
    for choice in choices:
        if not isinstance(choice, dict):
            continue
        delta = choice.get("delta")
        if not isinstance(delta, dict):
            continue
        reasoning = delta.get("reasoning")
        if not isinstance(reasoning, str) or not reasoning:
            continue
        if _reasoning_details_text(delta):
            # OpenRouter repeats the thought in reasoning_details and the client concatenates both.
            continue
        canonical = delta.get("reasoning_content")
        if canonical is not None and (not isinstance(canonical, str) or canonical.strip()):
            continue
        delta["reasoning_content"] = reasoning
        delta.pop("reasoning", None)
        changed = True
    return changed


UI_EVENTS_HEADER = "X-Unsloth-Events"
PEER_UI_FRAME_TYPES = frozenset({"generation_progress"})


def sanitize_provider_sse_line(line: str, allow_types: frozenset[str] = frozenset()) -> str | None:
    if not line.startswith("data:"):
        return line
    raw = line[5:].strip()
    if not raw or raw == "[DONE]":
        return line
    try:
        payload = json.loads(raw)
    except (TypeError, ValueError, json.JSONDecodeError):
        return line
    if not isinstance(payload, dict):
        return line

    normalized_reasoning = _normalize_reasoning_deltas(payload)
    forged_type = (
        isinstance(payload.get("type"), str)
        and payload["type"] in _CONTROL_TYPES
        and payload["type"] not in allow_types
    )
    forged_keys = [key for key in _CONTROL_KEYS if key in payload]
    if not normalized_reasoning and not forged_type and not forged_keys:
        return line

    cleaned: dict[str, Any] = {
        key: value
        for key, value in payload.items()
        if key not in forged_keys and not (forged_type and key == "type")
    }
    if not any(key in cleaned for key in _SUBSTANTIVE_KEYS):
        return None
    return "data: " + json.dumps(cleaned, separators = (",", ":"))


def _sse_payload(line: str) -> dict[str, Any] | None:
    if not line.startswith("data:"):
        return None
    raw = line[5:].strip()
    if not raw or raw == "[DONE]":
        return None
    try:
        payload = json.loads(raw)
    except (TypeError, ValueError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def is_ui_control_sse_line(line: str) -> bool:
    payload = _sse_payload(line)
    if payload is None:
        return False
    # isinstance first: an unhashable `type` raises on `in`.
    if not isinstance(payload.get("type"), str):
        return False
    return not any(key in payload for key in _SUBSTANTIVE_KEYS)


def strip_server_executed_tool_call(line: str, pending_call: bool = False) -> str | None:
    """Only for the Unsloth tool loop; on a plain proxy, calls must pass untouched."""
    return _strip_payload_tool_call(line, _sse_payload(line), pending_call)


def _strip_payload_tool_call(
    line: str, payload: dict[str, Any] | None, pending_call: bool
) -> str | None:
    choices = payload.get("choices") if payload else None
    if not isinstance(choices, list) or not choices:
        return line

    not_really_final = ("tool_calls", "stop", "function_call") if pending_call else ("tool_calls",)
    changed = False
    calls_withheld = False
    kept_choices = []
    for choice in choices:
        if not isinstance(choice, dict):
            kept_choices.append(choice)
            continue
        choice = dict(choice)
        withheld = False
        for src_key in ("delta", "message"):
            src = choice.get(src_key)
            # A legacy function_call is the caller's to run; the loop reads only tool_calls.
            if isinstance(src, dict) and "tool_calls" in src:
                src = {k: v for k, v in src.items() if k != "tool_calls"}
                choice[src_key] = src
                withheld = calls_withheld = True
        if choice.get("finish_reason") in not_really_final:
            # LocalAI closes tool_calls streams on "function_call", so it counts once a call is pending.
            choice["finish_reason"] = None
            withheld = True
        changed = changed or withheld
        kept_choices.append(choice)

    if not changed:
        return line
    payload = {**payload, "choices": kept_choices}
    if calls_withheld:
        payload.pop("_mcp_provenance", None)
    if not _choices_say_anything(kept_choices) and "usage" not in payload:
        return None
    return "data: " + json.dumps(payload, separators = (",", ":"))


def _payload_offers_tool_call(payload: dict[str, Any] | None) -> bool:
    """Tests key presence, not truthiness, to agree with the strip."""
    choices = payload.get("choices") if payload else None
    if not isinstance(choices, list):
        return False
    for choice in choices:
        if not isinstance(choice, dict):
            continue
        for src_key in ("delta", "message"):
            src = choice.get(src_key)
            if isinstance(src, dict) and "tool_calls" in src:
                return True
    return False


def _first_delta(payload: dict[str, Any] | None) -> dict[str, Any]:
    try:
        delta = payload["choices"][0]["delta"]
    except (KeyError, IndexError, TypeError):
        return {}
    return delta if isinstance(delta, dict) else {}


class ToolRoundTextBreak:
    """Adds a blank line between the text of two rounds with no tool card between them."""

    def __init__(self, enabled: bool = True) -> None:
        self._enabled = enabled
        self._shown = self._due = False
        self._gap = self._held = ""

    def round_ended(self) -> None:
        self._due = self._shown = self._enabled and self._shown

    def status(self, text: str) -> None:
        self._due = self._due or (self._shown and text == NUDGE_TOOL_CALLS_STATUS)

    def before(self, text: str) -> str:
        text, self._held = self._held + text, ""
        body = text.lstrip()
        if not body:
            if self._due:
                # The break goes before this whitespace: it may be the next line's indentation.
                self._held = text
                return ""
            self._gap += text
            return text
        if self._due:
            gap = self._gap + text[: len(text) - len(body)]
            text = "\n" * (2 - gap.count("\n")) + text
        self._shown, self._due = True, False
        self._gap = body[len(body.rstrip()) :]
        return text


class ServerToolCallStripper:
    """One instance per request. Once a call is withheld, the "stop" llama.cpp and vLLM close it with is blanked."""

    def __init__(self) -> None:
        self._pending_call = False
        self._owes_finish = False
        self._last_envelope: dict[str, Any] | None = None
        self._text_break = ToolRoundTextBreak()
        self._turn_called = False

    def arm(self) -> None:
        """For a text-healed call: the loop must call this before releasing the chunk that closes its turn."""
        self._note_call()
        self._pending_call = True
        self._owes_finish = True

    def end_turn(self) -> None:
        self._close_round()
        self._pending_call = False

    def _note_call(self) -> None:
        self._turn_called = True
        self._text_break.round_ended()

    def _close_round(self) -> None:
        if self._turn_called:
            self._text_break.round_ended()
        self._turn_called = False

    def strip(self, line: str) -> str | None:
        payload = _sse_payload(line)
        pending = self._pending_call or _payload_offers_tool_call(payload)
        out = _strip_payload_tool_call(line, payload, pending)
        ends_turn = _payload_ends_turn(payload)
        out_ends_turn = ends_turn if out is line else (out is not None and _line_ends_turn(out))
        self._pending_call = pending and not ends_turn
        if pending or (ends_turn and not out_ends_turn):
            # Armed on withhold: a provider may close on [DONE] alone.
            self._owes_finish = True
        if out_ends_turn:
            self._owes_finish = False
        self._remember_payload_envelope(payload)
        if out is not None:
            out = self._separate_text(out, payload)
        # Not the strip's key test: a provider may send an empty tool_calls beside ordinary text.
        if _first_delta(payload).get("tool_calls"):
            self._note_call()
        if ends_turn:
            self._close_round()
        return out

    def _separate_text(self, line: str, payload: dict[str, Any] | None) -> str:
        content = _first_delta(payload).get("content")
        if not isinstance(content, str):
            return line
        text = self._text_break.before(content)
        if text == content:
            return line
        payload = _sse_payload(line)
        payload["choices"][0]["delta"]["content"] = text
        return "data: " + json.dumps(payload, separators = (",", ":"))

    def _remember_payload_envelope(self, payload: dict[str, Any] | None) -> None:
        if not payload or "choices" not in payload:
            return
        envelope = {
            key: payload[key] for key in ("id", "object", "created", "model") if key in payload
        }
        if envelope:
            self._last_envelope = envelope

    def owed_terminal_chunk(self) -> str | None:
        """openai-node raises when a stream ends without a finish_reason."""
        if not self._owes_finish:
            return None
        self._owes_finish = False
        payload = dict(self._last_envelope or {})
        payload["choices"] = [{"index": 0, "delta": {}, "finish_reason": "stop"}]
        return "data: " + json.dumps(payload, separators = (",", ":"))


def _line_ends_turn(line: str) -> bool:
    return _payload_ends_turn(_sse_payload(line))


def _payload_ends_turn(payload: dict[str, Any] | None) -> bool:
    choices = payload.get("choices") if payload else None
    if not isinstance(choices, list):
        return False
    return any(
        isinstance(choice, dict) and choice.get("finish_reason") is not None for choice in choices
    )


def _choices_say_anything(choices: list[Any]) -> bool:
    for choice in choices:
        if not isinstance(choice, dict):
            return True
        if choice.get("finish_reason") is not None:
            return True
        for src_key in ("delta", "message"):
            src = choice.get(src_key)
            if isinstance(src, dict) and any(value for value in src.values()):
                return True
    return False
