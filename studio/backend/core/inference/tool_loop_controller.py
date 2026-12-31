# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Dependency-light per-response ledger for GGUF and safetensors loops; execution lives in backends."""

from __future__ import annotations

import ast
import copy
import json
import math
import re
import time
from collections import Counter, deque
from dataclasses import dataclass, field, replace
from typing import Any, Collection, Literal, Mapping, Sequence
from urllib.parse import urlparse

from core.inference.browser_agent import BROWSER_TOOL_NAMES, workspace_path_of
from core.inference.computer_use import COMPUTER_TOOL_NAME
from core.inference.context_window import LoopNotice
from core.inference.llama_tool_schema import unrelaxed
from core.inference.mcp_images import (
    SENTINEL as MCP_IMAGES,
    is_image_tool,
    mark_as_taken,
    split_images as split_mcp_images,
)
from core.inference.media_chat_tools import (
    ANSWER_QUESTION,
    CANNOT_EDIT,
    MEDIA_CHAT_TOOLS,
    PICTURE_CHAT_TOOLS,
)
from core.inference.quoted_calls import QUOTABLE_TOOLS, is_quoted_call
from core.inference.tool_facts import (
    ASK_USER_SHOWN,
    ASK_USER_TOOL_NAME,
    MEDIA_ERROR_NUDGE,
    MEDIA_GIVES_UP_NOTE,
    REPEATABLE,
    awaits_user,
    makes_media,
    reads_only,
    repeatable,
    safe_to_rerun,
)

# Provenance the envelope is trusted on; stamped by mcp_client.
MCP_TOOL_PREFIX = "mcp__"
# tools.MCP_TOOL_SEARCH_NAME; tools imports this module.
MCP_TOOL_SEARCH_NAME = "mcp_tool_search"
from utils.valid_unicode import valid_unicode
from core.inference.tool_call_parser import (
    RAG_SEARCH_TOOLS,
    RAG_STALE_SEARCH_LIMIT,
    RAG_STALE_SEARCH_NUDGE,
    TOOL_ERROR_NUDGE,
    TOOL_ERROR_PREFIXES,
)

# Never deduplicated: an identical call is new work.
REPEATABLE_TOOL_NAMES = REPEATABLE


_CANONICAL_HEAL_ARG = {
    "python": "code",
    "terminal": "command",
    "render_html": "code",
    # web_search declares no required argument, but a bare string is a query.
    "web_search": "query",
}

UNPARSED_ARGUMENTS_KEY = "__unsloth_unparsed_arguments__"


# Anything that ends a JSON token. A tail free of all of them never finished arriving.
_JSON_STRUCTURAL = frozenset(',:{}[]" \t\n\r')


def _reject_json_constant(name: str) -> Any:
    """Refuse ``NaN`` / ``Infinity``: ``json.loads`` takes them, ``JSON.parse`` does not."""
    raise ValueError(f"{name} is not JSON")


_STRICT_JSON_DECODER = json.JSONDecoder(parse_constant = _reject_json_constant)


def _looks_like_broken_json(raw: str) -> bool:
    """A cut-off call runs out of input; text that merely starts with a brace fails with input left."""
    text = raw.strip()
    if not text.startswith(("{", "[")):
        return False
    try:
        _STRICT_JSON_DECODER.decode(text)
    except json.JSONDecodeError as error:
        if error.msg.startswith("Unterminated string") or error.pos >= len(text):
            return True
        # A cut token reports at its start; a bad property name is malformed and healable.
        if error.msg.startswith("Expecting property name"):
            return False
        if error.msg.startswith("Extra data"):
            return False
        remainder = text[error.pos :]
        return bool(remainder) and not any(ch in _JSON_STRUCTURAL for ch in remainder)
    except (ValueError, RecursionError):
        # Digit cap, recursion limit or NaN/Infinity: unreadable is as broken as cut off.
        return True
    return False


def _single_string_argument(function: Mapping) -> "str | None":
    parameters = function.get("parameters")
    if not isinstance(parameters, Mapping):
        return None
    properties = parameters.get("properties")
    required = parameters.get("required")
    if not isinstance(properties, Mapping) or not isinstance(required, list):
        return None
    required_names = [item for item in required if isinstance(item, str)]
    if len(required_names) != 1:
        return None
    key = required_names[0]
    schema = properties.get(key)
    if not isinstance(schema, Mapping):
        return None
    kind = schema.get("type")
    if kind == "string" or (isinstance(kind, list) and "string" in kind):
        return key
    return None


def _healable_keys_from_schemas() -> "dict[str, str]":
    try:
        from core.inference.tools import ALL_TOOLS  # cycle at import time
    except Exception:  # healing must never break a chat
        return {}
    return _healable_keys_from(ALL_TOOLS)


def _healable_keys_from(tools) -> "dict[str, str]":
    keys: dict[str, str] = {}
    for tool in tools or []:
        function = tool.get("function") if isinstance(tool, Mapping) else None
        if not isinstance(function, Mapping):
            continue
        name = str(function.get("name") or "")
        if not name:
            continue
        key = _single_string_argument(function)
        if key is not None:
            keys[name] = key
    return keys


_HEAL_ARG_CACHE: "dict[str, str] | None" = None


def _heal_arg_key(tool_name: str, tool_schemas = None) -> "str | None":
    """MCP tools are absent from ALL_TOOLS, so tool_schemas must also be read."""
    global _HEAL_ARG_CACHE
    if tool_name in _CANONICAL_HEAL_ARG:
        return _CANONICAL_HEAL_ARG[tool_name]
    if _HEAL_ARG_CACHE is None:
        _HEAL_ARG_CACHE = _healable_keys_from_schemas()
    key = _HEAL_ARG_CACHE.get(tool_name)
    if key is not None or not tool_schemas:
        return key
    # Not cached: one chat's MCP tools must not decide another chat's healing.
    return _healable_keys_from(tool_schemas).get(tool_name)


def _unreadable_arguments_summary(fragment: str) -> dict[str, str]:
    """Must parse as JSON: a replayed arguments field that does not fails the whole request."""
    return {
        "error": (f"arguments were cut off after {len(fragment)} characters and could not be read")
    }


TRUNCATED_TOOL_TURN_MESSAGE = (
    "The model stopped before completing its tool calls. These tool calls were not run. "
    "Retry with smaller changes or more room for the response."
)


_ONE_SHOT_TOOLS = frozenset({"render_html", "render_openui", ASK_USER_TOOL_NAME})
_OPENUI_MAX_REJECTIONS = 2  # Original call plus one repair.
OPENUI_SKIPPED_RESULT = "OpenUI submission skipped."

NoopReason = Literal[
    "duplicate",
    "disabled",
    "forced_mismatch",
    "render_html_repeat",
    "awaiting_answer",
    "schema_needed",
    "quoted",
]
ToolAction = Literal["execute", NoopReason]


@dataclass(frozen = True)
class CoercedArguments:
    arguments: dict[str, Any]
    healed: bool = False


def canonical_arguments_text(arguments: Any) -> str:
    """Not sorted: the replay must match the token sequence already in the prompt cache."""
    return json.dumps(arguments, ensure_ascii = False, sort_keys = False, separators = (",", ":"))


@dataclass(frozen = True)
class ToolCallDecision:
    action: ToolAction
    tool_name: str
    arguments: dict[str, Any]
    tool_call_id: str = ""
    # For an id-less call this is the client-minted spelling, not the replayed id.
    card_call_id: str = ""
    key: str = ""
    provenance: dict[str, Any] = field(default_factory = dict)
    status_text: str = ""
    noop_result: str = ""
    session_id: str = ""
    waited: bool = field(default = False, compare = False, repr = False)
    output: int | None = field(default = None, compare = False, repr = False)

    @property
    def should_execute(self) -> bool:
        return self.action == "execute"

    def run(self, execute, **kwargs) -> Any:
        from .tools import _WHOLE_OUTPUT  # import cycle

        whole: list[int] = []
        _WHOLE_OUTPUT.set(whole)
        started = time.perf_counter()
        result = execute(self.tool_name, self.arguments, **kwargs)
        timed_out = bool(_TIMED_OUT.search(str(result)))
        if self.tool_name in _SANDBOX_TOOLS:
            shown = (
                whole[0] if whole else strip_result_for_model(result, self.tool_name, redact = False)
            )
            object.__setattr__(self, "output", hash((shown, timed_out)))
        waited = time.perf_counter() - started >= _WAITED_S and not timed_out
        object.__setattr__(self, "waited", waited)
        return result

    @property
    def card_id(self) -> str:
        return self.card_call_id or self.tool_call_id

    @property
    def emit_visible_events(self) -> bool:
        return self.should_execute

    @property
    def noop_reason(self) -> NoopReason | None:
        if self.action == "execute":
            return None
        return self.action

    @property
    def unparsed_fragment(self) -> "str | None":
        """The internal UNPARSED_ARGUMENTS_KEY must not leak to the card or replay."""
        if isinstance(self.arguments, Mapping) and UNPARSED_ARGUMENTS_KEY in self.arguments:
            return str(self.arguments.get(UNPARSED_ARGUMENTS_KEY) or "")
        return None

    def tool_start_payload(self) -> dict[str, Any]:
        fragment = self.unparsed_fragment
        arguments = {"raw": fragment} if fragment is not None else self.arguments
        payload = {
            "tool_name": self.tool_name,
            "tool_call_id": self.card_id,
            "arguments": arguments,
            # Re-encoding `arguments` in the browser would round ids past 2**53 (JSON.parse).
            "arguments_text": canonical_arguments_text(arguments),
            "provenance": self.provenance,
        }
        if self.tool_name == COMPUTER_TOOL_NAME and fragment is None:
            from core.inference.computer_use import policy as computer_policy
            payload["computer_use"] = computer_policy.call_asks(self.arguments, self.session_id)
        return payload

    def tool_start_event(self) -> dict[str, Any]:
        return {"type": "tool_start", **self.tool_start_payload()}

    def tool_approved_event(self, approval_id: str) -> dict[str, Any]:
        return {
            "type": "tool_approved",
            "tool_name": self.tool_name,
            "tool_call_id": self.card_id,
            "approval_id": approval_id,
        }

    def tool_denied_event(self, reason: str | None) -> dict[str, Any]:
        from state.tool_approvals import DECISION_ANSWERED, denied_tool_message
        outcome = "denied" if reason in (None, DECISION_ANSWERED) else reason
        return {
            "type": "tool_end",
            "tool_name": self.tool_name,
            "tool_call_id": self.card_id,
            "result": denied_tool_message(reason),
            "provenance": {**self.provenance, "approval_outcome": outcome},
        }

    def as_assistant_tool_call(self) -> dict[str, Any]:
        fragment = self.unparsed_fragment
        tool_call: dict[str, Any] = {
            "type": "function",
            "function": {
                "name": self.tool_name,
                # Must parse as JSON: llama-server 500s while rendering the template otherwise.
                "arguments": json.dumps(_unreadable_arguments_summary(fragment))
                if fragment is not None
                else canonical_arguments_text(self.arguments),
            },
        }
        if self.tool_call_id:
            tool_call["id"] = self.tool_call_id
        return tool_call


@dataclass(frozen = True)
class ToolCallCompletion:
    decision: ToolCallDecision
    result: str
    is_error: bool = False
    executed: bool = False

    def tool_end_payload(self) -> dict[str, Any]:
        # Mask here too: the frontend persists this payload and replays it.
        result = self.result
        return {
            "tool_name": self.decision.tool_name,
            "tool_call_id": self.decision.card_id,
            "result": redact_studio_credentials(result) if isinstance(result, str) else result,
            "provenance": self.decision.provenance,
        }

    def tool_end_event(self) -> dict[str, Any]:
        return {"type": "tool_end", **self.tool_end_payload()}

    def tool_message(self) -> dict[str, Any]:
        if not self.executed:
            raise ValueError("No-op completions are internal nudges, not tool messages")
        return self.model_message()

    def model_message(self) -> dict[str, Any]:
        """No-op decisions are not tool output, so they return as a hidden user nudge."""
        if not self.executed:
            return LoopNotice(role = "user", content = self.result)

        content = strip_result_for_model(self.result, self.decision.tool_name)
        if self.is_error:
            content += self.decision.provenance.get("model_suffix") or TOOL_ERROR_NUDGE
        message: dict[str, Any] = {
            "role": "tool",
            "name": self.decision.tool_name,
            "content": content,
        }
        if self.decision.tool_call_id:
            message["tool_call_id"] = self.decision.tool_call_id
        return message

    def mcp_images(self) -> list[dict]:
        if not self.executed or not is_image_tool(self.decision.tool_name):
            return []
        return mark_as_taken(split_mcp_images(self.result)[1], self.decision.tool_name)


@dataclass(frozen = True)
class _ToolCallRecord:
    key: str
    is_error: bool
    executed: bool
    action: ToolAction


def _json_default(value: Any) -> str:
    return str(value)


def canonical_tool_call_key(tool_name: str, arguments: Mapping[str, Any]) -> str:
    canonical_args = json.dumps(
        dict(arguments),
        ensure_ascii = False,
        sort_keys = True,
        separators = (",", ":"),
        default = _json_default,
    )
    return f"{tool_name}:{canonical_args}"


# "0"/"1" are left out: a native `0` arrives already typed, so they would mean two things
_SCHEMA_TRUE_WORDS = frozenset({"true", "yes"})
_SCHEMA_FALSE_WORDS = frozenset({"false", "no"})
# RecursionError is not a ValueError; deep model output would escape as a 500.
_DECODE_ERRORS = (ValueError, RecursionError)
_LITERAL_ERRORS = (*_DECODE_ERRORS, SyntaxError, MemoryError)


# Group 1 is the closing quote; the end tail stops finditer rescanning.
_JSON_STRING_RE = re.compile(r'"(?:[^"\\]|\\.)*(?:(")|\\?$)', re.S)
_JSON_CLOSER = {"[": "]", "{": "}"}


def _balanced(segment: str, opened: "list[str]") -> str:
    kept: list[str] = []
    for ch in segment:
        if ch in _JSON_CLOSER:
            opened.append(_JSON_CLOSER[ch])
            kept.append(ch)
        elif ch in "]}":
            if opened:
                kept.append(opened.pop())
        else:
            kept.append(ch)
    return "".join(kept)


def _repair_json_value(text: str) -> Any:
    parts: list[str] = []
    opened: list[str] = []
    cursor = 0
    open_string = ""
    for match in _JSON_STRING_RE.finditer(text):
        parts += [_balanced(text[cursor : match.start()], opened), match.group()]
        open_string = "" if match.group(1) else '"'
        cursor = match.end()
    parts += [_balanced(text[cursor:], opened), open_string, *reversed(opened)]
    try:
        return json.loads("".join(parts), strict = False)
    except _DECODE_ERRORS:
        return None


# `nullable` is OpenAPI 3.0's spelling of a type union.
_READ_KEYWORDS = frozenset(
    {
        "type",
        "nullable",
        "properties",
        "items",
        "prefixItems",
        "additionalItems",
        "additionalProperties",
    }
)
# cannot move a declaration out of reach: annotations, and constraints that only reject
_INERT_KEYWORDS = frozenset(
    {
        "title",
        "description",
        "default",
        "examples",
        "example",
        "deprecated",
        "readOnly",
        "writeOnly",
        "format",
        "$comment",
        "$schema",
        "$id",
        "$anchor",
        "$defs",
        "definitions",
        "enum",
        "const",
        "required",
        "dependentRequired",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
        "minLength",
        "maxLength",
        "pattern",
        "minItems",
        "maxItems",
        "uniqueItems",
        "minContains",
        "maxContains",
        "minProperties",
        "maxProperties",
    }
)
_UNION_KEYWORDS = frozenset({"anyOf", "oneOf"})
# An unknown type name is as unreadable as an unknown keyword.
_JSON_SCHEMA_TYPES = frozenset(
    {
        "array",
        "boolean",
        "integer",
        "null",
        "number",
        "object",
        "string",
    }
)
_KNOWN_KEYWORDS = _READ_KEYWORDS | _INERT_KEYWORDS | _UNION_KEYWORDS


def _readable(spec: Any) -> bool:
    """Allowlist: composition, references or newer drafts can move declarations out of reach."""
    return isinstance(spec, Mapping) and spec.keys() <= _KNOWN_KEYWORDS


def _read_schema(spec: Any) -> "tuple[Any, str | None, bool]":
    """Every union branch must name a type, or an integer branch would turn "001" into 1."""
    spec = unrelaxed(spec)
    if not _readable(spec):
        return None, None, False
    union = _UNION_KEYWORDS & spec.keys()
    if union and (len(union) > 1 or not _READ_KEYWORDS.isdisjoint(spec)):
        return None, None, False
    kind = spec.get("type")
    chosen = spec
    if isinstance(kind, str):
        named = [kind]
    elif isinstance(kind, list):
        named = list(kind)
    elif union:
        branches = spec.get("anyOf") or spec.get("oneOf")
        if not isinstance(branches, list) or not branches:
            return None, None, False
        named = []
        for branch in branches:
            branch = unrelaxed(branch)
            name = branch.get("type") if _readable(branch) else None
            if not isinstance(name, str) or _UNION_KEYWORDS & branch.keys():
                return None, None, False
            named.append(name)
            if named[-1] != "null":
                chosen = branch
    elif kind is None:
        return spec, None, False
    else:
        return None, None, False
    if not named or not all(isinstance(name, str) and name in _JSON_SCHEMA_TYPES for name in named):
        return None, None, False
    if chosen.get("nullable") is True:
        named.append("null")
    rest = [k for k in named if k != "null"]
    if len(rest) > 1 or (not rest and "null" not in named):
        return None, None, False
    return chosen, rest[0] if rest else None, "null" in named


_MAX_SCHEMA_DEPTH = 8


def _coerce_declared_value(text: str, declared: str, repair: bool) -> Any:
    stripped = text.strip()
    if declared == "boolean":
        lowered = stripped.lower()
        if lowered in _SCHEMA_TRUE_WORDS:
            return True
        if lowered in _SCHEMA_FALSE_WORDS:
            return False
    elif declared in ("integer", "number"):
        try:
            # float() would round 9007199254740993, which an already-numeric argument keeps.
            return int(stripped)
        except ValueError:
            pass
        try:
            number = float(stripped)
        except (ValueError, OverflowError):
            return text
        # "nan"/"inf" parse, but json.dumps writes them bare and the client rejects that.
        if math.isfinite(number) and (declared == "number" or number.is_integer()):
            return number
    elif declared == "array":
        return _coerce_container(text, list, repair)
    elif declared == "object":
        return _coerce_container(text, dict, repair)
    return text


def _usable_container(value: Any, want: type) -> bool:
    """Must survive json.dumps re-encoding: int keys return as str."""
    if not isinstance(value, want):
        return False
    try:
        dumped = json.dumps(value, allow_nan = False, sort_keys = True, ensure_ascii = False)
        dumped.encode("utf-8")  # a lone surrogate survives dumps and dies encoding the reply
        return json.loads(dumped) == value
    except (TypeError, ValueError, RecursionError):
        return False


def _coerce_container(text: str, want: type, repair: bool) -> Any:
    try:
        parsed = json.loads(text, strict = False)
    except _DECODE_ERRORS:
        parsed = None
    if _usable_container(parsed, want):
        return parsed
    try:
        literal = ast.literal_eval(text)
    except _LITERAL_ERRORS:
        literal = None
    if isinstance(literal, tuple):
        literal = list(literal)
    if _usable_container(literal, want):
        return literal
    repaired = _repair_json_value(text) if repair else None
    return repaired if _usable_container(repaired, want) else text


def _coerce_by_property(value: Any, spec: Any, depth: int, repair: bool) -> Any:
    if depth >= _MAX_SCHEMA_DEPTH:
        return value
    spec, declared, nullable = _read_schema(spec)
    if spec is None:
        return value
    if isinstance(value, str):
        if declared == "string":
            return value
        if nullable and value.strip().lower() == "null":
            return None
        if declared is None:
            return value
        value = _coerce_declared_value(value, declared, repair)
    # Descend only with the same declaration the conversion needs, or the syntaxes disagree.
    if declared == "object" and isinstance(value, Mapping):
        nested = spec.get("properties")
        nested = nested if isinstance(nested, Mapping) else {}
        extra = spec.get("additionalProperties")
        extra = extra if isinstance(extra, Mapping) else None
        if nested or extra:
            return {
                k: _coerce_by_property(v, nested.get(k, extra), depth + 1, repair)
                for k, v in value.items()
            }
    elif declared == "array" and isinstance(value, list):
        items = spec.get("items")
        prefix = items if isinstance(items, list) else spec.get("prefixItems")
        if isinstance(prefix, list):
            # A schema per position: draft-07 tuple `items`, 2020-12 `prefixItems`.
            rest = spec.get("additionalItems") if isinstance(items, list) else items
            return [
                _coerce_by_property(v, prefix[i] if i < len(prefix) else rest, depth + 1, repair)
                for i, v in enumerate(value)
            ]
        if isinstance(items, Mapping):
            return [_coerce_by_property(v, items, depth + 1, repair) for v in value]
    return value


def _restore_string_arguments(
    arguments: Mapping[str, Any], tool: Mapping[str, Any]
) -> tuple[dict, bool]:
    """A server without the tool's schema (Strata) reads strings as JSON; False if one can't be restored exactly."""
    properties = ((tool.get("function") or {}).get("parameters") or {}).get("properties") or {}
    restored, exact = dict(arguments), True
    for name, value in arguments.items():
        if (
            value is None
            or isinstance(value, str)
            or _read_schema(properties.get(name))[1] != "string"
        ):
            continue
        restored[name] = json.dumps(value, ensure_ascii = False)
        exact = exact and isinstance(value, int)
    return restored, exact


def coerce_arguments_by_schema(
    arguments: Mapping[str, Any],
    properties: Any,
    *,
    repair: bool = False,
) -> dict:
    """XML values arrive as raw text, and bool("false") is True."""
    if not isinstance(properties, Mapping) or not properties:
        return dict(arguments)
    return {k: _coerce_by_property(v, properties.get(k), 0, repair) for k, v in arguments.items()}


def _declared_properties(tool_name: str, tool_schemas) -> Any:
    for tool in tool_schemas or []:
        function = tool.get("function") if isinstance(tool, Mapping) else None
        if not isinstance(function, Mapping) or function.get("name") != tool_name:
            continue
        parameters = function.get("parameters")
        return parameters.get("properties") if isinstance(parameters, Mapping) else None
    return None


_EMPTY_OBJECT_BLOCKERS = (
    "$ref",
    "allOf",
    "anyOf",
    "oneOf",
    "not",
    "if",
    "required",
    "minProperties",
)


def _accepts_empty_object(tool_name: str, tool_schemas) -> bool:
    """True only if {} is valid by the schema's own keys; a $ref or combinator could still demand an argument."""
    for tool in tool_schemas or []:
        function = tool.get("function") if isinstance(tool, Mapping) else None
        if not isinstance(function, Mapping) or function.get("name") != tool_name:
            continue
        parameters = function.get("parameters")
        if parameters is None:
            return True
        return (
            isinstance(parameters, Mapping)
            and parameters.get("type", "object") == "object"
            and not any(parameters.get(key) for key in _EMPTY_OBJECT_BLOCKERS)
        )
    return False


def _mcp_tool_specs(tool_names: Collection[str]) -> dict[str, Any]:
    try:
        from core.inference.tools import mcp_tool_specs  # cycle at import time
        from core.inference.chat_template_helpers import neutralize_tool_descriptions
        found = mcp_tool_specs(tool_names)
    except Exception:  # an unknown tool stays disabled
        return {}
    specs: dict[str, Any] = {}
    for name, spec in found.items():
        try:
            neutralized = neutralize_tool_descriptions([spec])
        except Exception:  # an unknown tool stays disabled
            continue
        if neutralized and neutralized[0] is not None:
            specs[name] = neutralized[0]
    return specs


def _mcp_tool_spec(tool_name: str) -> Any:
    return _mcp_tool_specs([tool_name]).get(tool_name)


def _mcp_tool_search_specs(result: str) -> list:
    names = []
    for line in result.splitlines():
        if not line.startswith("  schema: "):
            continue
        try:
            schema = json.loads(line.removeprefix("  schema: "))
        except (ValueError, TypeError):
            continue
        name = _tool_name_from_schema(schema) if isinstance(schema, Mapping) else None
        if name:
            names.append(name)
    specs = _mcp_tool_specs(names) if names else {}
    return [specs[name] for name in names if name in specs]


def _tool_name_key(name: str) -> str:
    return name.lower().replace("-", "_")


def _canonical_tool_name(name: str, allowed: Collection[str]) -> "str | None":
    """Never matches an execution-class or MCP tool, which needs its exact name."""
    # ASCII only: Unicode case folding maps other letters onto ASCII ones.
    if not name or not name.isascii():
        return None
    key = _tool_name_key(name)
    matches = [tool for tool in allowed if _tool_name_key(tool) == key]
    if len(matches) != 1:
        return None
    match = matches[0]
    if match in _tool_healing_exec_names() or match.startswith(MCP_TOOL_PREFIX):
        return None
    return match


_WEB_FETCH_ALIASES = frozenset(
    {"web_fetch", "webfetch", "fetch", "fetch_url", "url_fetch", "fetch_page", "fetch_webpage"}
)


def _web_fetch_alias(name: str, raw_args: Any, allowed: Collection[str]) -> bool:
    if "web_search" not in allowed or not name or not name.isascii():
        return False
    if _tool_name_key(name) not in _WEB_FETCH_ALIASES:
        return False
    if any(_tool_name_key(tool) == _tool_name_key(name) for tool in allowed):
        return False
    args = raw_args
    if isinstance(args, str):
        try:
            args = json.loads(args) if args.strip() else {}
        except ValueError:
            return False
    if not isinstance(args, Mapping):
        return False
    from core.inference.tools import _resolve_web_search_args  # cycle at import time

    _query, url = _resolve_web_search_args(dict(args))
    return bool(url)


def _tool_healing_exec_names() -> "frozenset[str]":
    from core.tool_healing import EXECUTION_CLASS_TOOL_NAMES  # cycle at import time
    return EXECUTION_CLASS_TOOL_NAMES


def _relaxed_arguments(raw_args: str, properties: Any) -> "dict | None":
    from core.inference.relaxed_json import relaxed_json_object  # failure path only

    repaired = relaxed_json_object(raw_args)
    if not repaired:
        return None
    if (
        isinstance(properties, Mapping)
        and properties
        and not any(k in properties for k in repaired)
    ):
        return None
    return repaired


def coerce_tool_arguments(
    raw_args: Any,
    *,
    heal: bool,
    tool_name: str = "",
    tool_schemas = None,
) -> CoercedArguments:
    """Schema typing is not gated on heal: healing invents structure, the schema is the tool's contract."""
    properties = _declared_properties(tool_name, tool_schemas) if tool_name else None
    if isinstance(raw_args, Mapping):
        return CoercedArguments(
            coerce_arguments_by_schema(raw_args, properties, repair = heal), False
        )
    if isinstance(raw_args, str):
        try:
            # NaN/Infinity would replay as JSON no provider parses.
            parsed = _STRICT_JSON_DECODER.decode(raw_args)
            if isinstance(parsed, Mapping):
                return CoercedArguments(
                    coerce_arguments_by_schema(parsed, properties, repair = heal), False
                )
        except (ValueError, RecursionError):
            # Must not raise: this runs before the budget gate, so a raise aborts the whole turn.
            pass
        if heal:
            # Near-JSON spells an object; wrapping it would run the tool on the call's source.
            repaired = _relaxed_arguments(raw_args, properties)
            if repaired is not None:
                return CoercedArguments(
                    coerce_arguments_by_schema(repaired, properties, repair = heal), True
                )
            # Truncated JSON object, not a bare string: wrapping it would pass the fragment.
            key = (
                None
                if _looks_like_broken_json(raw_args)
                else _heal_arg_key(tool_name, tool_schemas)
            )
            if key is not None:
                return CoercedArguments({key: raw_args}, True)
            # Do not invent a key: the model gets blamed for it as a type error.
            return CoercedArguments({UNPARSED_ARGUMENTS_KEY: raw_args}, False)
        return CoercedArguments({"raw": raw_args}, False)
    return CoercedArguments({}, False)


def tool_event_provenance(**flags: object) -> dict[str, object]:
    provenance: dict[str, object] = {"source": "local"}
    for key, value in flags.items():
        if value is not None and value is not False:
            provenance[key] = value
    return provenance


def mcp_display_parts(tool_name: str) -> "tuple[str, str] | None":
    if not tool_name.startswith("mcp__"):
        return None
    parts = tool_name.split("__", 2)
    if len(parts) < 3 or not parts[1] or not parts[2]:
        return None
    try:
        from core.inference.tools import _mcp_raw_tool_name
        from storage import mcp_servers_db

        server = mcp_servers_db.get_server_for_tool(parts[1])
        display = (server or {}).get("display_name")
        return (str(display), _mcp_raw_tool_name(tool_name)) if display else None
    except Exception:
        return None


def provisional_tool_provenance(tool_name: str) -> dict[str, object]:
    mcp = mcp_display_parts(tool_name)
    return tool_event_provenance(
        provisional = True,
        mcp_server = mcp[0] if mcp else None,
        mcp_tool = mcp[1] if mcp else None,
    )


def status_for_tool(tool_name: str, arguments: Mapping[str, Any]) -> str:
    if tool_name == "web_search":
        url = str(arguments.get("url") or "").strip()
        if url:
            from core.inference.tools import _normalize_url_scheme

            try:
                parsed = urlparse(_normalize_url_scheme(url))
            except ValueError:
                # Outside the fetch's exception handler: raising here kills the turn.
                return "Reading page..."
            if parsed.scheme in ("http", "https") and parsed.hostname:
                host = parsed.hostname
                if host.startswith("www."):
                    host = host[4:]
                return f"Reading: {host}"
            return "Reading page..."
        image_queries = arguments.get("image_queries")
        images = (
            ", ".join(str(q) for q in image_queries[:5])
            if isinstance(image_queries, list) and image_queries
            else ""
        )
        query = str(arguments.get("query") or "").strip()
        if images and not query:
            return f"Finding images: {images}"
        if images:
            return f"Searching: {query} (images: {images})"
        return f"Searching: {arguments.get('query', '')}"
    if tool_name == "python":
        preview = str(arguments.get("code") or "").strip().split("\n")[0][:60]
        return f"Running Python: {preview}" if preview else "Running Python..."
    if tool_name == "terminal":
        preview = str(arguments.get("command") or "")[:60]
        return f"Running: {preview}" if preview else "Running command..."
    if tool_name == "view_image":
        return "Viewing image: " + str(arguments.get("path") or "")[:80]
    if tool_name in MEDIA_CHAT_TOOLS:
        if tool_name == "edit_picture":
            return "Editing picture: " + str(arguments.get("prompt") or "")[:60]
        kind = "image" if tool_name == "generate_image" else "video"
        return f"Generating {kind}: " + str(arguments.get("prompt") or "")[:60]
    if tool_name == "edit_file":
        path = str(arguments.get("path") or "").strip()
        name = path.replace("\\", "/").rstrip("/").rpartition("/")[2]
        return f"Editing: {name}" if name else "Editing file..."
    if tool_name in BROWSER_TOOL_NAMES:
        return _browser_status(tool_name, arguments)
    if tool_name == COMPUTER_TOOL_NAME:
        from core.inference.computer_use import status_text
        return status_text(arguments)
    mcp = mcp_display_parts(tool_name)
    if mcp:
        return f"Calling: {mcp[0]} · {mcp[1]}"
    return f"Calling: {tool_name}"


def _browser_status(tool_name: str, arguments: Mapping[str, Any]) -> str:
    def text(key: str, limit: int = 60) -> str:
        return " ".join(str(arguments.get(key) or "").split())[:limit]

    ref = text("ref", 12)
    if tool_name == "browser_navigate":
        url = text("url", 4096)
        if url.lower() in ("back", "forward", "reload"):
            return {
                "back": "Going back",
                "forward": "Going forward",
                "reload": "Reloading the page",
            }[url.lower()]
        path = workspace_path_of(url)
        if path:
            name = path.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
            return f"Opening: {name}" if name else "Opening a file..."
        try:
            host = urlparse(url if "://" in url else f"https://{url}").hostname or ""
        except ValueError:
            host = ""
        host = host[4:] if host.startswith("www.") else host
        return f"Opening: {host}" if host else "Opening a page..."
    if tool_name == "browser_snapshot":
        return "Reading the page"
    if tool_name == "browser_find":
        query = text("query")
        return f"Finding: {query}" if query else "Finding on the page..."
    if tool_name == "browser_click":
        return f"Clicking: {ref}" if ref else "Clicking the page"
    if tool_name == "browser_type":
        preview = text("text", 40)
        return f"Typing: {preview}" if preview else "Typing..."
    if tool_name == "browser_select":
        value = text("value", 40)
        return f"Choosing: {value}" if value else "Choosing an option..."
    if tool_name == "browser_scroll":
        return "Scrolling up" if text("direction").lower() == "up" else "Scrolling down"
    if tool_name == "browser_press_key":
        key = text("key", 20)
        return f"Pressing: {key}" if key else "Pressing a key..."
    if tool_name == "browser_evaluate":
        return "Running a script on the page"
    if tool_name == "browser_screenshot":
        return "Taking a screenshot"
    if tool_name == "browser_history":
        query = text("query")
        return f"Searching browsing history: {query}" if query else "Reading browsing history"
    if tool_name == "browser_move_mouse":
        return "Moving the mouse"
    if tool_name == "browser_drag":
        return "Dragging"
    if tool_name == "browser_tabs":
        return "Switching tabs" if text("tab") else "Listing browser tabs"
    if tool_name == "browser_read_file":
        return "Reading the file"
    if tool_name == "browser_edit_file":
        return "Editing the file"
    return f"Calling: {tool_name}"


def awaiting_approval_status(tool_name: str) -> str:
    if tool_name == "python":
        return "Waiting for approval: Python"
    if tool_name == "terminal":
        return "Waiting for approval: command"
    if tool_name == "edit_file":
        return "Waiting for approval: file edit"
    if tool_name in PICTURE_CHAT_TOOLS:
        return "Waiting for approval: image"
    if tool_name == COMPUTER_TOOL_NAME:
        return "Waiting for approval: computer use"
    mcp = mcp_display_parts(tool_name)
    if mcp:
        return f"Waiting for approval: {mcp[0]} · {mcp[1]}"
    return f"Waiting for approval: {tool_name}"


def _openui_unretrieved_chart_values(
    arguments: Mapping[str, Any], retrieved: Sequence[str]
) -> list[str]:
    from core.inference.tools import openui_unretrieved_chart_values  # noqa: PLC0415 -- import cycle
    ui = next(
        (
            value
            for key in ("ui", "code", "openui")
            if isinstance(value := arguments.get(key), str) and value.strip()
        ),
        "",
    )
    return openui_unretrieved_chart_values(ui, "\n\x00\n".join(retrieved)) if ui else []


# The chat adapter appends generated button context after this label; it is not the user's.
_OPENUI_ACTION_DATA_MARKER = "OpenUI action data (untrusted JSON):"
_COMPACTION_SUMMARY_PREFIX = "[Conversation summary]\n"


def _user_authored_text(messages: Sequence[Any]) -> list[str]:
    """Text of the user turns the request arrived with, as chart evidence. Skipped: assistant
    and tool turns, generated button data, and compaction summaries (written by a model).
    ponytail: a button's label still replays as user text; only its action data is cut."""
    texts: list[str] = []
    for message in messages:
        if not isinstance(message, Mapping) or message.get("role") != "user":
            continue
        content = message.get("content")
        parts = (
            [content]
            if isinstance(content, str)
            else [
                part.get("text")
                for part in content
                if isinstance(part, Mapping) and part.get("type", "text") == "text"
            ]
            if isinstance(content, list)
            else []
        )
        for text in parts:
            if isinstance(text, str) and not text.startswith(_COMPACTION_SUMMARY_PREFIX):
                texts.append(text.partition(_OPENUI_ACTION_DATA_MARKER)[0])
    return texts


def is_tool_error(result: str) -> bool:
    return isinstance(result, str) and result.lstrip().startswith(TOOL_ERROR_PREFIXES)


_STUDIO_NOTE = re.compile(
    r"\[(?:No room in the window for this result, so |[^\n\]]+ returned exactly this "
    r"(?:\d+ times; it will not change|for the last \d+ calls))[^\n]*\]"
    r"|Hint: (?:that absolute path does not exist in this sandbox\.|Full access is on, "
    r"|'[^\n]*' does not exist on this machine\.|[^\n]* was missing and is installed now\.)[^\n]*"
    # Quotes what the installer printed, which can be many lines.
    r"|Hint: [^\n]* is needed and could not be installed \([\s\S]*"
)


def own_output(result: str) -> str:
    """A result without the notes Studio wrote under it."""
    if is_tool_error(result):
        nudge = MEDIA_ERROR_NUDGE if MEDIA_ERROR_NUDGE in result else TOOL_ERROR_NUDGE
        above, _, after = result.rpartition(nudge)
        # Followed by anything but a further note, it is a quote in the output.
        if above and (not after or after.startswith("\n\n")):
            result = above
    while True:
        result = result.rstrip()
        starts = (result.rfind("\n["), result.rfind("\nHint: "))
        note = next((s for s in starts if s > 0 and _STUDIO_NOTE.fullmatch(result, s + 1)), None)
        if note is None:
            return result
        result = result[:note]


TOOL_MODEL_SUFFIX_KEY = "studio_model_suffix"


def with_appended_text(content, text: str):
    """A part list gets a text part, since str() ships images as base64 prose."""
    if isinstance(content, list):
        return [*content, {"type": "text", "text": text}]
    return f"{content}{text}"


def restore_replayed_tool_results(messages: Sequence[Any]) -> list[Any]:
    """Tool results as the model saw them on replay, so the cached prefix holds; idempotent."""
    out = list(messages)
    searches = {}
    for i, message in enumerate(out):
        if not isinstance(message, dict) or message.get("role") != "tool":
            continue
        content = message.get("content")
        if not isinstance(content, str):
            continue
        if message.get("name") in _SOURCE_MAP_TOOLS and "\n__RAG_SOURCES__:" in content:
            content, sources = _split_rag_sources(content)
            if sources and message["name"] == "search_knowledge_base":
                documents = _source_documents(sources)
                if documents:
                    searches[i] = (content, documents)
        extra = message.get("extra_content")
        suffix = extra.get(TOOL_MODEL_SUFFIX_KEY) if isinstance(extra, dict) else None
        suffix = suffix if isinstance(suffix, str) else ""
        # `in`: restored output may carry feedback after the nudge.
        noted = any(n in content for n in (TOOL_ERROR_NUDGE, MEDIA_ERROR_NUDGE))
        noted = noted or suffix.startswith(MEDIA_ERROR_NUDGE)
        nudge = TOOL_ERROR_NUDGE if is_tool_error(content) and not noted else ""
        restored = {**message, "content": content}
        if nudge or suffix:
            # Before any envelope, as live: text after the image array breaks its parse.
            from core.inference.tools import _split_frontend_suffix
            body, envelope = _split_frontend_suffix(content, message.get("name"))
            restored["content"] = body + nudge + suffix + envelope
        if isinstance(extra, dict) and TOOL_MODEL_SUFFIX_KEY in extra:
            rest = {k: v for k, v in extra.items() if k != TOOL_MODEL_SUFFIX_KEY}
            if rest:
                restored["extra_content"] = rest
            else:
                restored.pop("extra_content", None)
        if restored != message:
            out[i] = restored
    if searches:
        from core.rag.citation_numbers import without_removed_passages
        missing = _removed_documents(
            {doc for _, docs in searches.values() for doc in docs.values()}
        )
        if missing:
            for i, (body, docs) in searches.items():
                removed = {n for n, doc in docs.items() if doc in missing}
                if removed:
                    suffix = out[i]["content"][len(body) :]
                    out[i]["content"] = without_removed_passages(body, removed) + suffix
    return out


def _strip_mcp_ui_suffix(result: str) -> str:
    """The payload is one JSON line, so the scan stops there; images may follow."""
    marker = "\n__MCP_UI__:"
    start = result.rfind(marker)
    if start == -1:
        return result
    payload_start = start + len(marker)
    end = result.find("\n", payload_start)
    if end == -1:
        end = len(result)
    try:
        payload = json.loads(result[payload_start:end])
    except (ValueError, RecursionError):
        return result
    if not isinstance(payload, dict) or not isinstance(payload.get("resourceUri"), str):
        return result
    return (result[:start] + result[end:]).rstrip()


def _strip_files_sentinel(result: str) -> str:
    """Validated, not split on sight, so a tool quoting the marker does not lose the rest."""
    marker = "\n__FILES__:"
    start = result.rfind(marker)
    if start == -1:
        return result
    payload_start = start + len(marker)
    end = result.find("\n__", payload_start)
    if end == -1:
        end = len(result)
    try:
        entries = json.loads(result[payload_start:end])
    except (ValueError, TypeError, RecursionError):
        return result
    if not isinstance(entries, list) or not all(_is_file_entry(e) for e in entries):
        return result
    return result[:start] + result[end:]


def _is_file_entry(entry: object) -> bool:
    return (
        isinstance(entry, dict)
        and isinstance(entry.get("name"), str)
        and bool(entry.get("name"))
        and (entry.get("size") is None or isinstance(entry.get("size"), int))
    )


_FOLDER_SENTINEL = re.compile(r"\n__FOLDER__:\d+(?=\n__IMAGES__:|\Z)")


def _strip_images_sentinel(result: str) -> str:
    marker = "\n__IMAGES__:"
    end = len(result)
    cut = -1
    while True:
        start = result.rfind(marker, 0, end)
        if start == -1:
            break
        try:
            images = json.loads(result[start + len(marker) : end])
        except (ValueError, RecursionError):
            break
        if not isinstance(images, list) or not images:
            break
        if not all(isinstance(image, str) and image for image in images):
            break
        cut = start
        end = start
    return result if cut == -1 else result[:cut].rstrip()


def _strip_table_sentinel(result: str) -> str:
    body, marker, payload = result.rpartition("\n__TABLE__:")
    try:
        valid = bool(marker) and isinstance(json.loads(payload), dict)
    except (ValueError, RecursionError):
        valid = False
    return body if valid else result


def _source_documents(sources: list) -> dict[int, str]:
    documents = {}
    for source in sources:
        if not isinstance(source, dict):
            return {}
        number, document = source.get("citationId"), source.get("documentId")
        if type(number) is not int or number in documents:
            return {}
        if not isinstance(document, str) or not document:
            return {}
        documents[number] = document
    return documents


def _removed_documents(ids: set[str]) -> set[str]:
    import sqlite3
    from contextlib import closing
    from storage import rag_db

    present = set()
    try:
        with closing(rag_db.get_metadata_connection()) as conn:
            for batch, marks in rag_db._id_batches(ids):
                rows = conn.execute(
                    f"SELECT id FROM documents d WHERE id IN ({marks}) AND NOT EXISTS "
                    "(SELECT 1 FROM linked_folder_retired_scopes r WHERE r.scope=d.scope)",
                    batch,
                )
                present.update(row[0] for row in rows)
    except (sqlite3.Error, OSError, UnicodeError):
        return set()
    return ids - present


def _split_rag_sources(result: str) -> tuple[str, list]:
    """Size is deliberately unbounded: the gate on the emitting tools keeps MCP text out."""
    head, sep, payload = result.rpartition("\n__RAG_SOURCES__:")
    if not sep:
        return result, []
    try:
        sources = json.loads(payload)
    except (ValueError, RecursionError):
        return result, []
    if not isinstance(sources, list):
        return result, []
    return head.rstrip(), sources


# Only these emit the file envelope; an MCP tool or fetched page ending in __FILES__ is content.
_SANDBOX_TOOLS = frozenset({"python", "terminal"})
_FILE_SENTINEL_TOOLS = _SANDBOX_TOOLS | {"edit_file"} | MEDIA_CHAT_TOOLS

# Only an MCP result can carry the UI envelope; mcp_client defuses tool-written ones.
_MCP_TOOL_PREFIX = "mcp__"

# Only these emit an image envelope or source map; elsewhere a trailing one is content.
_IMAGE_SENTINEL_TOOLS = _SANDBOX_TOOLS | {"code_execution", "generate_image", "edit_picture"}
_SOURCE_MAP_TOOLS = frozenset({"search_knowledge_base", "search_conversation"})
# background_task: the job may have written files since, so each check is new work.
_WORKSPACE_TOOLS = _SANDBOX_TOOLS | {"edit_file", "view_image", "background_task"}

_SETTLED_RESULTS = 3
_WAITED_S = 5.0
POLL_TOOLS = _SANDBOX_TOOLS | {"background_task"}
_TIMED_OUT = re.compile(r"^Execution timed out after \d+ seconds\.$", re.M)
_SAME_FAILURES = 10
_SAME_RESULTS = 200
_SAME_ERRORS = 30
_MEDIA_CORRECTIONS = 3
_MEDIA_WORDING = frozenset({"prompt", "negative_prompt", "seed", "text", "lyrics"})
# An MCP tool that may change something is exempt; for Studio's own look-ups a short result counts too.
_SAME_CONTENTS = 50
_CONTENT_CHARS = 200
_SAME_CONTENT_NOTES = range(3, _SAME_CONTENTS, 5)


def _same_content_note(tool_name: str, times: int) -> str:
    return f"[{tool_name} returned exactly this for the last {times} calls, although they differ.]"


def _looks_up(tool_name: str) -> bool:
    """Studio's own fetch-only tools: waiting for one or getting a short answer is no work done."""
    own = tool_name in RAG_SEARCH_TOOLS or safe_to_rerun(tool_name) or reads_only(tool_name)
    return own and not tool_name.startswith(_MCP_TOOL_PREFIX)


def _reruns_after_new_work(tool_name: Any) -> bool:
    return tool_name in _WORKSPACE_TOOLS or str(tool_name or "").startswith(_MCP_TOOL_PREFIX)


# Cached in the clear for CLI reuse, so masked before the model sees it.
_STUDIO_API_KEY_RE = re.compile(
    # 8, not 32: a truncated result can end mid-key. Hex only, so `sk-unsloth-internal-...` survives.
    r"sk-unsloth-[0-9a-fA-F]{8,}"
    # `desktop-` + token_urlsafe(48); the floor keeps "desktop-app" out of it.
    r"|desktop-[A-Za-z0-9_-]{40,}"
)
_STUDIO_SECRET_MASK = "[redacted]"


def redact_studio_credentials(text: str) -> str:
    """Substring scans first: the regex alternation has no literal to anchor on."""
    if "sk-unsloth-" not in text and "desktop-" not in text:
        return text
    return _STUDIO_API_KEY_RE.sub(_STUDIO_SECRET_MASK, text)


def strip_result_for_model(
    result: str,
    tool_name: "str | None" = None,
    *,
    redact: bool = True,
) -> str:
    """redact=False keeps the strip suffix-only for _split_frontend_suffix; model_message still masks later."""
    if tool_name is None or tool_name == "web_search":
        from .search_images import strip_images_suffix
        result = strip_images_suffix(result)
    result = split_mcp_images(result)[0]
    # After the image strip, which leaves the UI envelope as the tail.
    if tool_name is None or tool_name.startswith(_MCP_TOOL_PREFIX):
        result = _strip_mcp_ui_suffix(result)
    if tool_name is None or tool_name in _FILE_SENTINEL_TOOLS:
        result = _FOLDER_SENTINEL.sub("", _strip_files_sentinel(result))
    if tool_name is None or tool_name in _IMAGE_SENTINEL_TOOLS:
        result = _strip_images_sentinel(result)
    # Last: it precedes the other envelopes.
    if tool_name is None or tool_name in _SANDBOX_TOOLS:
        result = _strip_table_sentinel(result)
    if tool_name is None or tool_name in _SOURCE_MAP_TOOLS:
        result, _ = _split_rag_sources(result)
    return redact_studio_credentials(result) if redact else result


class RagSearchProgress:
    __slots__ = ("_seen", "_stale", "_last_number")

    def __init__(self, conversation: Sequence[Mapping[str, Any]] = ()) -> None:
        from core.rag.citation_numbers import last_citation

        self._seen: set = set()
        self._stale = 0
        self._last_number = last_citation(conversation)

    def count_from(self, conversation: Sequence[Mapping[str, Any]]) -> None:
        """Continue after passages that joined the conversation outside a search the model made."""
        from core.rag.citation_numbers import last_citation
        self._last_number = max(self._last_number, last_citation(conversation))

    def number(self, tool_name: str, result: Any) -> Any:
        if tool_name != "search_knowledge_base" or not isinstance(result, str):
            return result
        from core.inference.tools import RAG_SOURCES_SENTINEL, _split_frontend_suffix
        from core.rag.citation_numbers import cite_reminder, renumber

        body, suffix = _split_frontend_suffix(result, tool_name)
        before, found, payload = suffix.partition(RAG_SOURCES_SENTINEL)
        try:
            sources = json.loads(payload) if found else []
        except ValueError:
            return result
        if not sources:
            return result
        body = renumber(body, sources, self._last_number) + cite_reminder(sources)
        self._last_number += len(sources)
        return body + before + found + json.dumps(sources, ensure_ascii = False)

    def annotate(self, tool_name: str, result: Any) -> Any:
        if tool_name not in RAG_SEARCH_TOOLS or not isinstance(result, str):
            return result
        from core.inference.tools import RAG_SOURCES_SENTINEL, _split_frontend_suffix

        result = self.number(tool_name, result)
        body, suffix = _split_frontend_suffix(result, tool_name)
        _, found, payload = suffix.partition(RAG_SOURCES_SENTINEL)
        # A quoted chat message can end in text that only looks like a source map.
        try:
            sources = json.loads(payload) if found else []
        except ValueError:
            sources = []
        # A result cut to the room left can list passages the model never received.
        shown = {
            source["chunkId"]
            for source in sources
            if isinstance(source, dict)
            and isinstance(source.get("chunkId"), str)
            and isinstance(source.get("text"), str)
            and source["text"] in body
        }
        if shown - self._seen:
            self._seen |= shown
            self._stale = 0
        elif shown or body.startswith("No "):
            self._stale += 1
            if self._stale >= RAG_STALE_SEARCH_LIMIT:
                return body + RAG_STALE_SEARCH_NUDGE + suffix
        return result


def deferred_nudge_text(msgs: Sequence[dict]) -> str:
    return "\n\n".join(dict.fromkeys(msg["content"] for msg in msgs))


def append_deferred_nudges(conversation: list, msgs: Sequence[dict]) -> None:
    """A nudge must never split tool_calls from their role=tool replies."""
    if msgs:
        conversation.append(LoopNotice(role = "user", content = deferred_nudge_text(msgs)))


# Enough to list a turn or two of calls; the rest is counted, as an endless list would fill the window.
_SKIPPED_CALLS_CHARS = 4_000


def tool_call_limit_nudge(
    tool_calls: Sequence[Mapping[str, Any]],
    limit: int,
    *,
    final: bool = False,
    unavailable_tools: Collection[str] = (),
) -> dict:
    described = []
    room = _SKIPPED_CALLS_CHARS
    for tool_call in tool_calls:
        function = tool_call.get("function") or {}
        arguments = function.get("arguments", {})
        if not isinstance(arguments, str):
            arguments = canonical_arguments_text(arguments)
        skipped = f"{function.get('name', '')} {arguments}"
        room -= len(skipped)
        if described and room < 0:
            described.append(f"and {len(tool_calls) - len(described)} more")
            break
        described.append(skipped)
    follow_up = (
        "Do not describe results you did not receive."
        if final
        else "Call them again if you still need their results, and do not describe results "
        "you did not receive."
    )
    if not final and unavailable_tools:
        retryable_names = sorted(
            {(call.get("function") or {}).get("name", "") for call in tool_calls}
            - set(unavailable_tools)
        )
        follow_up = (
            f"Do not retry {', '.join(sorted(unavailable_tools))}; "
            "these tools are no longer available."
        )
        if retryable_names:
            follow_up += (
                f" You may retry the skipped calls for {', '.join(retryable_names)} "
                "if you still need their results."
            )
        follow_up += " Do not describe results you did not receive."
    return LoopNotice(
        role = "user",
        content = (
            f"{len(tool_calls)} more tool call(s) in this batch were not executed because "
            f"at most {limit} tool calls run per turn: {'; '.join(described)}. {follow_up}"
        ),
    )


# Every one stays in the prompts of the chat.
_UNRUN_CALLS_CHARS = 1_200


def unrun_calls_card(calls: Sequence[str]) -> tuple[str, dict, str]:
    """Name, arguments and result of the one card that stands for calls written as plain text."""
    lines, room, listed = [], _UNRUN_CALLS_CHARS, 0
    for call, times in Counter(calls).items():
        room -= len(call)
        if lines and room < 0:
            lines.append(f"and {len(calls) - listed} more")
            break
        listed += times
        call = call[:_UNRUN_CALLS_CHARS] + "..." * (len(call) > _UNRUN_CALLS_CHARS)
        lines.append(f"{call} ({times} times)" if times > 1 else call)
    try:
        first = json.loads(calls[0])
    except ValueError:
        first = {}
    # Read from the text: the call may be spelled too badly to parse.
    written = re.search(r'"(?:name|function)"\s*:\s*"([^"]+)"', calls[0])
    name = first.get("name") or first.get("function") or (written[1] if written else "tool")
    arguments = first.get("parameters") or first.get("arguments")
    if not isinstance(arguments, dict) or len(calls[0]) > _UNRUN_CALLS_CHARS:
        arguments = {}
    result = (
        f"None of these {len(calls)} calls ran, because they were written as plain text:\n"
        + "\n".join(lines)
        + "\n\nDo not write them again. Answer the user's request yourself now, in the format the user asked for."
    )
    return name, arguments, result


def _tool_name_from_schema(tool: Mapping[str, Any]) -> str:
    function = tool.get("function")
    if not isinstance(function, Mapping):
        return ""
    name = function.get("name")
    return str(name or "")


_CUT_RESULT = re.compile(
    r"\n\n\.\.\. \((?:tool result )?(?:truncated|\d+ chars total)|no context room left"
)
_LISTED_TOOL_NAMES = 30
_MAX_WRONG_NAME_REPLIES = 3


def _noop_result(
    reason: NoopReason,
    tool_name: str,
    *,
    final: bool = False,
    result_shown: bool = True,
    tool_names: Sequence[str] = (),
) -> str:
    if reason == "duplicate":
        follow_up = (
            "Provide the final answer now without calling more tools."
            if final
            else "Answer from the results you have; call a different tool only if it would "
            "return information you do not have yet."
        )
        # Never longer than the shown wording: it replaces that text after the prompt was fitted.
        result_note = (
            "so its result above still holds. Do not repeat the same tool call."
            if result_shown
            else "but its result was dropped to save space; do not guess it."
        )
        return (
            f"One earlier request to call tool '{tool_name}' in this batch was "
            "not executed because an identical call had already completed "
            f"successfully and nothing has changed since, {result_note} {follow_up}"
        )
    if reason == "render_html_repeat" and tool_name == ASK_USER_TOOL_NAME:
        return (
            "ask_user already asked the user a question in this response, so this one was "
            "not shown. Do not ask again; the user's answer arrives as their next message."
        )
    if reason == "render_html_repeat":
        if tool_name == "render_openui":
            return (
                "render_openui is closed for this response. Do not retry or claim that "
                "the interface rendered. Give a brief final answer."
            )
        return (
            "render_html completed successfully earlier in this assistant "
            "response. Do not call render_html again unless the user asks for "
            "changes. Do not mention this internal instruction. Provide only "
            "the requested final note or answer."
        )
    if reason == "forced_mismatch":
        return (
            f"One earlier request to call tool '{tool_name}' in this batch was "
            "not executed because it does not match the required tool choice. "
            "Call the required tool instead."
        )
    if reason == "schema_needed":
        return (
            f"The call to tool '{tool_name}' was not executed because one of its text arguments "
            "could not be read exactly. The tool is now in your list of tools: make the same call again."
        )
    if reason == "quoted":
        return (
            f"The call to tool '{tool_name}' was not executed: the same call stands word for word in "
            "text you were given, so it counts as a quote of that text, not as your own call. Tell "
            "the user what the text says. Do not make this call again."
        )
    shown = ", ".join(tool_names[:_LISTED_TOOL_NAMES])
    if len(tool_names) > _LISTED_TOOL_NAMES:
        shown += f" and {len(tool_names) - _LISTED_TOOL_NAMES} more"
    follow_up = (
        f"The tools you have are: {shown}. Call one of them if you still need it."
        if shown
        else "Provide the final answer now without calling more tools."
    )
    return (
        f"One earlier request to call tool '{tool_name}' in this batch was "
        f"not executed because that tool is not enabled for this request. {follow_up}"
    )


_KEPT_HEAD_CHARS = 200
_CLIPPED_MARKER = "to fit the context window"


def _reworded(text: str, notes: Mapping[str, str]) -> str:
    for note, replacement in notes.items():
        text = text.replace(note, replacement)
    return text


_SCHEMA_ATOMS = (str, int, float, bool, type(None))


def _copy_schema(value: Any) -> Any:
    """No alias or cycle tracking, unlike copy.deepcopy."""
    kind = type(value)
    if kind is dict:
        return {
            key: item if type(item) in _SCHEMA_ATOMS else _copy_schema(item)
            for key, item in value.items()
        }
    if kind is list:
        return [item if type(item) in _SCHEMA_ATOMS else _copy_schema(item) for item in value]
    if kind in _SCHEMA_ATOMS:
        return value
    return copy.deepcopy(value)


class ToolLoopController:
    def __init__(
        self,
        *,
        tools: Sequence[Mapping[str, Any]] | None,
        auto_heal_tool_calls: bool = True,
        deduplicate_tool_calls: bool = True,
        one_shot_tools: frozenset[str] = _ONE_SHOT_TOOLS,
        duplicate_noop_limit: int = 2,
        session_id: str | None = None,
        thread_id: str | None = None,
        loaded_mcp_tools: Collection[str] = (),
        client_tool_names: Collection[str] = (),
    ) -> None:
        self._session_id = session_id
        self._thread_id = thread_id
        self._restrict_to_allowed = tools is not None
        self._tools = [_copy_schema(dict(tool)) for tool in (tools or [])]
        self._allowed_tool_names = {
            name for name in (_tool_name_from_schema(tool) for tool in self._tools) if name
        }
        # Caller-run tools are offered, never a source of server behavior (MCP search, URL alias).
        self._client_tool_names = frozenset(client_tool_names)
        self._mcp_search = (
            MCP_TOOL_SEARCH_NAME in self._allowed_tool_names
            and MCP_TOOL_SEARCH_NAME not in self._client_tool_names
        )
        if self._mcp_search:
            self._allowed_tool_names.update(
                _mcp_tool_specs(loaded_mcp_tools) if loaded_mcp_tools else ()
            )
        self._auto_heal_tool_calls = auto_heal_tool_calls
        self._deduplicate_tool_calls = deduplicate_tool_calls
        self.mcp_listing_held = False
        self.release_mcp_listing = False
        self._mcp_found: set[str] | None = None
        self._one_shot_tools = one_shot_tools
        self._completed_one_shot_tools: set[str] = set()
        # Not offered again in this reply; a call already made beside the refused one still runs.
        self._withdrawn_tools: set[str] = set()
        self._openui_rejections = 0
        # web_search results seen this turn: chart data must come from them.
        self._retrieved_text: list[str] = []
        # User turns of the first prompt: later prompts add only server nudges and tool output.
        self._user_text: list[str] | None = None
        self._successful_keys: set[str] = set()
        self._results: dict[str, dict[str, Any]] = {}
        self._unsent: set[str] = set()
        self._rerun_grant: dict[str, str] = {}
        self._reran: dict[str, int] = {}
        self._shown_later: set[str] = set()
        # Address -> key of the read that showed all of the page: other search words show nothing new.
        self._whole_pages: dict[Any, str] = {}
        # Duplicate note text -> (keys it was sent for, its wording once a result is dropped).
        self._duplicate_notes: dict[str, tuple[set[str], str]] = {}
        # A note stays reworded once its result is back: a prompt only grows at its end.
        self._reworded: dict[int, tuple[Any, Any]] = {}
        self._workspace_ran: set[str] = set()
        self._workspace_novel = 0
        self._workspace_novel_at: dict[str, int] = {}
        self._same_output: dict[str, tuple[int, int]] = {}
        self._new_outputs = 0
        self._duplicate_noop_counts: dict[str, int] = {}
        self._duplicate_noop_limit = max(1, duplicate_noop_limit)
        self._history: list[_ToolCallRecord] = []
        self._batch_start: int | None = None
        self._wrong_name_replies = 0
        self._wrong_name_batch: int | None = -1
        self._refused_batch = self._ended_by_refusal = False
        self._declined: Counter[str] = Counter()
        self._batch_names_a_tool = False
        self._pictures: Any = None
        self._force_final_answer = False
        # Hashed: a result can hold images.
        self._outcomes: set[tuple[str, int]] = set()
        self._failed_again = 0
        self._nothing_new = 0
        self._errors: set[tuple[str, int]] = set()
        self._same_errors = 0
        self._media_refused: set[tuple[int, str]] = set()
        self._media_refused_before: set[tuple[int, str]] = set()
        self._media_refusals = 0
        self._media_repeated = self._media_gave_up = False
        self._batch_last_id: str | None = None
        self._contents: deque[tuple[str, int]] = deque(maxlen = 4)
        self._same_contents = self._same_content = 1
        self._awaiting_user = False
        self._asked_user = False

    @property
    def asked_user(self) -> bool:
        return self._asked_user

    @property
    def awaiting_user(self) -> bool:
        return self._awaiting_user

    @property
    def retrying_wrong_name(self) -> bool:
        return self._wrong_name_batch == self._batch_start and not self.force_final_answer

    @property
    def refused_unasked(self) -> bool:
        return self._refused_batch

    def begin_batch(self, tool_calls: Sequence[Mapping[str, Any]] | None = None) -> None:
        self._awaiting_user = self._refused_batch = self._ended_by_refusal = False
        self._batch_start = len(self._history)
        if self._media_refused:
            self._media_repeated = self._media_only_repeats()
            self._media_refusals = self._media_refusals + 1 if self._same_refusals() else 1
            self._media_refused_before, self._media_refused = self._media_refused, set()
        self._batch_last_id = tool_calls[-1].get("id") if tool_calls else None
        self._batch_names_a_tool = any(
            self.resolved_tool_name((call.get("function") or {}).get("name"))
            in self._allowed_tool_names
            for call in tool_calls or ()
        )
        pictures = sum(
            self.resolved_tool_name((call.get("function") or {}).get("name")) in PICTURE_CHAT_TOOLS
            for call in tool_calls or ()
        )
        self._pictures = None
        if pictures:
            from .chat_media_swap import PictureBatch
            self._pictures = PictureBatch(pictures)

    def before_tool(self, decision: ToolCallDecision) -> None:
        if self._pictures is None:
            return
        if decision.tool_name in PICTURE_CHAT_TOOLS:
            from .chat_media_swap import picture_batch
            picture_batch.set(self._pictures)
        else:
            self._pictures.close(None)

    def end_batch(self, timeout: float = 1.0) -> bool:
        if self._pictures is None:
            return True
        if not self._pictures.close(timeout):
            return False
        pictures, self._pictures = self._pictures, None
        pictures.check_chat()
        return True

    def is_answer_sign(self, name: Any) -> bool:
        return (
            ANSWER_QUESTION in self._allowed_tool_names - self._client_tool_names
            and self.resolved_tool_name(name) == ANSWER_QUESTION
        )

    def take_answer_sign(self, tool_calls: list | None) -> tuple[list, bool]:
        """The calls without answer_question, and whether it was the only one: then the same messages are sent again."""
        kept = [
            call
            for call in tool_calls or ()
            if not self.is_answer_sign((call.get("function") or {}).get("name"))
        ]
        if len(kept) == len(tool_calls or ()):
            return tool_calls or [], False
        # Beside another call the user wants both, so that call runs and its tools stay.
        self._withdrawn_tools |= {ANSWER_QUESTION} | (set() if kept else PICTURE_CHAT_TOOLS)
        return kept, not kept

    def _may_have_changed(self, tool_name: str, key: str) -> bool:
        return (
            tool_name in _SANDBOX_TOOLS
            and self._same_output.get(key, (0, 0))[1] < _SETTLED_RESULTS
            and not any(call.key == key for call in self._history[self._batch_start or 0 :])
        )

    def _progress(self) -> int:
        return len(self._results) + self._new_outputs

    def _drive_continuation(self, name: str, arguments: dict) -> str | None:
        # Only a placeholder for the preceding successful first page in this batch.
        token = arguments.get("pageToken")
        if (
            not isinstance(token, str)
            or not re.fullmatch(
                r"\$?next_?page_?token(?:_?from_?(?:first|previous)_?(?:call|result))?\$?",
                token,
                re.IGNORECASE,
            )
            or self._batch_start is None
            or len(self._history) <= self._batch_start
            or name in self._client_tool_names
            or not name.endswith(("__list_recent_files", "__search_files"))
        ):
            return None
        previous = self._history[-1]
        first = {k: v for k, v in arguments.items() if k != "pageToken"}
        if (
            not previous.executed
            or previous.is_error
            or previous.key != canonical_tool_call_key(name, first)
        ):
            return None
        content = self._results.get(previous.key, {}).get("content")
        if not isinstance(content, str) or not content.startswith("Google Drive returned "):
            return None
        from storage import mcp_servers_db

        row = mcp_servers_db.get_server_for_tool(name.split("__", 2)[1])
        if not row or row.get("connector_id") != "google-drive":
            return None
        # A clipped page must be retried with a smaller size, not skipped.
        try:
            page = json.loads(content.partition("\n")[2])
        except (ValueError, RecursionError):
            return None
        ref = page.get("nextPageToken") if isinstance(page, dict) else None
        return ref if isinstance(ref, str) and ref else None

    def note_user_turns(self, messages: Sequence[Any]) -> None:
        """Chart evidence from the request's user turns; the first call wins."""
        if self._user_text is None:
            self._user_text = _user_authored_text(messages)

    def messages_to_send(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Call on each fitted prompt before it is sent."""
        self.note_user_turns(messages)
        missing = {key for key in self._results if not self._result_in(key, messages)}
        self._unsent = {key for key in missing if self._reran.get(key, 0) < self._progress()}
        self._rerun_grant.clear()
        self._whole_pages = {
            address: key
            for address, key in self._whole_pages.items()
            if not self._clipped_in(key, messages)
        }
        stale = {
            note: removed
            for note, (keys, removed) in self._duplicate_notes.items()
            if keys & missing
        }
        if not stale and not self._reworded:
            return messages
        reworded = []
        for source in messages:
            _, message = self._reworded.get(id(source), (source, source))
            content = message.get("content")
            if message.get("role") == "assistant":
                new = content
            elif isinstance(content, str):
                new = _reworded(content, stale)
            elif isinstance(content, list):
                new = [
                    {**part, "text": _reworded(part["text"], stale)}
                    if isinstance(part, Mapping) and isinstance(part.get("text"), str)
                    else part
                    for part in content
                ]
            else:
                new = content
            if new != content:
                message = {**message, "content": new}
                self._reworded[id(source)] = (source, message)
            reworded.append(message)
        return reworded

    def _clipped_in(self, key: str, messages: Sequence[Mapping[str, Any]]) -> bool:
        shown = self._results[key]
        return any(
            message.get("role") == "tool"
            and message.get("tool_call_id") == shown.get("tool_call_id")
            and message.get("content") != shown["content"]
            and _CLIPPED_MARKER in str(message.get("content"))
            for message in messages
        )

    def _result_in(self, key: str, messages: Sequence[Mapping[str, Any]]) -> bool:
        shown = self._results[key]
        for message in messages:
            if message.get("role") != "tool":
                continue
            if message.get("tool_call_id") != shown.get("tool_call_id"):
                continue
            if message.get("name", shown["name"]) != shown["name"]:
                continue
            body = message.get("content")
            if isinstance(body, list):
                body = "".join(
                    str(part.get("text") or "") for part in body if isinstance(part, Mapping)
                )
            if not isinstance(body, str):
                continue
            head = shown["content"]
            if _CLIPPED_MARKER in body:
                head = head[:_KEPT_HEAD_CHARS]
            if body == shown["content"] or (head and body.startswith(head)):
                return True
        return False

    @property
    def history(self) -> tuple[_ToolCallRecord, ...]:
        return tuple(self._history)

    @property
    def finished_tools(self) -> frozenset[str]:
        """Offered no more in this run."""
        return frozenset(self._completed_one_shot_tools)

    @property
    def force_final_answer(self) -> bool:
        return self._force_final_answer or self._media_gave_up

    def has_active_tools(self) -> bool:
        return not self.force_final_answer and any(
            _tool_name_from_schema(tool)
            not in self._completed_one_shot_tools | self._withdrawn_tools
            for tool in self._tools
        )

    def active_tools(self, *, include_deferred: bool = False) -> list[dict[str, Any]]:
        if self.force_final_answer:
            return []
        active: list[dict[str, Any]] = []
        tools = self._tools
        if include_deferred and self._mcp_search:
            declared = {_tool_name_from_schema(tool) for tool in tools}
            deferred = sorted(self._allowed_tool_names - declared)
            specs = _mcp_tool_specs(deferred) if deferred else {}
            tools = tools + [specs[name] for name in deferred if name in specs]
        for tool in tools:
            name = _tool_name_from_schema(tool)
            if name in self._completed_one_shot_tools or name in self._withdrawn_tools:
                continue
            active.append(_copy_schema(tool))
        return active

    def resolved_tool_name(self, name: str) -> str:
        name = str(name or "").strip()
        if self._auto_heal_tool_calls and name not in self._allowed_tool_names:
            return _canonical_tool_name(name, self._allowed_tool_names) or name
        return name

    def fill_empty_arguments(self, tool_calls: list) -> None:
        for call in tool_calls:
            function = call.get("function") if isinstance(call, Mapping) else None
            if not isinstance(function, dict):
                continue
            arguments = function.get("arguments")
            if isinstance(arguments, str) and not arguments.strip():
                name = self.resolved_tool_name(function.get("name"))
                if _accepts_empty_object(name, self._call_schemas(name)[0]):
                    function["arguments"] = "{}"

    def _call_schemas(self, tool_name: str) -> tuple[list, Any]:
        extra_schema = None
        if (
            self._mcp_search
            and tool_name.startswith(MCP_TOOL_PREFIX)
            and tool_name not in {_tool_name_from_schema(tool) for tool in self._tools}
        ):
            extra_schema = _mcp_tool_spec(tool_name)
        return self._tools + ([extra_schema] if extra_schema is not None else []), extra_schema

    def prepare_call(
        self,
        tool_call: Mapping[str, Any],
        *,
        forced: bool = False,
        provisional: bool = False,
        allowed_tool_names: Collection[str] | None = None,
    ) -> ToolCallDecision:
        function = tool_call.get("function")
        function = function if isinstance(function, Mapping) else {}
        tool_name = str(function.get("name") or "").strip()
        name_healed = False
        if self._auto_heal_tool_calls and tool_name not in self._allowed_tool_names:
            canonical = _canonical_tool_name(tool_name, self._allowed_tool_names)
            if canonical is not None:
                tool_name, name_healed = canonical, True
            elif _web_fetch_alias(
                tool_name,
                function.get("arguments", {}),
                self._allowed_tool_names - self._client_tool_names,
            ):
                tool_name, name_healed = "web_search", True
        # Deferred schemas must not shift the cached prompt prefix.
        tool_schemas, extra_schema = self._call_schemas(tool_name)
        if extra_schema is not None:
            self._allowed_tool_names.add(tool_name)
        coerced = coerce_tool_arguments(
            function.get("arguments", {}),
            heal = self._auto_heal_tool_calls,
            tool_name = tool_name,
            tool_schemas = tool_schemas,
        )
        arguments = coerced.arguments
        exact = True
        if extra_schema is not None and self.mcp_listing_held:
            arguments, exact = _restore_string_arguments(arguments, extra_schema)
        # A client's own tool of that name has its own parameters.
        own = tool_name == "web_search" and tool_name not in self._client_tool_names
        if own and UNPARSED_ARGUMENTS_KEY not in arguments:
            from core.inference.tools import canonicalize_web_search_arguments
            arguments = canonicalize_web_search_arguments(arguments)
        page_healed = False
        if self._auto_heal_tool_calls and tool_name.startswith(MCP_TOOL_PREFIX):
            if ref := self._drive_continuation(tool_name, arguments):
                arguments = {**arguments, "pageToken": ref}
                page_healed = True
        key = canonical_tool_call_key(tool_name, arguments)
        if own and "start" not in arguments:
            key = self._whole_pages.get(arguments.get("url"), key)
        mcp = mcp_display_parts(tool_name)
        provenance = tool_event_provenance(
            healed = coerced.healed or name_healed or page_healed,
            forced = forced,
            provisional = provisional,
            mcp_server = mcp[0] if mcp else None,
            mcp_tool = mcp[1] if mcp else None,
        )
        action: ToolAction = "execute"
        noop = ""
        call_id = str(tool_call.get("id") or "")
        rerun = (
            key in self._unsent
            and safe_to_rerun(tool_name)
            and self._rerun_grant.setdefault(key, call_id) == call_id
        )
        if tool_name in self._completed_one_shot_tools:
            action = "render_html_repeat"
            noop = _noop_result("render_html_repeat", tool_name)
        elif allowed_tool_names is not None and tool_name not in allowed_tool_names:
            action = "forced_mismatch"
            noop = _noop_result("forced_mismatch", tool_name)
        elif self._restrict_to_allowed and tool_name not in self._allowed_tool_names:
            action = "disabled"
            noop = _noop_result("disabled", tool_name)
        elif self._asked_user:
            action = "awaiting_answer"
            noop = "Skipped while waiting for the user's answer."
        elif not exact:
            action = "schema_needed"
            noop = _noop_result("schema_needed", tool_name)
        elif (
            self._deduplicate_tool_calls
            and key in self._successful_keys
            and not rerun
            and not repeatable(tool_name)
            and not self._may_have_changed(tool_name, key)
            and tool_name != MCP_TOOL_SEARCH_NAME
        ):
            # Browser repeats hit the live page and media reseeds, so those are new work.
            action = "duplicate"
            noop = _noop_result("duplicate", tool_name)

        return ToolCallDecision(
            action = action,
            tool_name = tool_name,
            arguments = arguments,
            tool_call_id = call_id,
            card_call_id = str(tool_call.get("card_id") or ""),
            key = key,
            provenance = provenance,
            status_text = status_for_tool(tool_name, arguments),
            noop_result = noop,
            # The conversation, not the project its sandbox is shared with.
            session_id = self._thread_id or self._session_id or "",
        )

    def reprepare_call(
        self,
        decision: ToolCallDecision,
        *,
        forced: bool = False,
        provisional: bool = False,
        allowed_tool_names: Collection[str] | None = None,
    ) -> ToolCallDecision:
        """Replay, status and duplicate key must describe the arguments that actually execute."""
        tool_call = decision.as_assistant_tool_call()
        if decision.card_call_id:
            tool_call["card_id"] = decision.card_call_id
        refreshed = self.prepare_call(
            tool_call,
            forced = forced,
            provisional = provisional,
            allowed_tool_names = allowed_tool_names,
        )
        # Keep first-parse provenance, e.g. whether a local model's bare argument was healed.
        refreshed.provenance.update(decision.provenance)
        return refreshed

    def quotes_a_call(
        self,
        decision: ToolCallDecision,
        tool_call: Mapping[str, Any],
        chat: Sequence[Mapping[str, Any]],
    ) -> bool:
        """A code call the model only repeats from a page, a file or the user's text.
        chat: every message, also those a compaction took out of the prompt, without what it wrote instead."""
        name = decision.tool_name
        if not decision.should_execute or not (
            name in QUOTABLE_TOOLS or name.startswith(MCP_TOOL_PREFIX)
        ):
            return False
        if any(call.executed and call.key == decision.key for call in self._history):
            return False
        written = str((tool_call.get("function") or {}).get("name") or "").strip()
        names = {name, written or name}
        return is_quoted_call(names, decision.arguments, chat)

    def refused_as_quote(self, decision: ToolCallDecision) -> ToolCallDecision:
        return replace(
            decision, action = "quoted", noop_result = _noop_result("quoted", decision.tool_name)
        )

    def record_result(self, decision: ToolCallDecision, result: Any) -> ToolCallCompletion:
        result_text = valid_unicode(result if isinstance(result, str) else str(result))
        failed = is_tool_error(result_text)
        if decision.tool_name in MEDIA_CHAT_TOOLS and result_text == CANNOT_EDIT:
            self._withdrawn_tools |= PICTURE_CHAT_TOOLS | {ANSWER_QUESTION}
        self._declined.pop(decision.key, None)
        self._wrong_name_replies = 0
        if decision.tool_name == "web_search" and not failed:
            self._retrieved_text.append(result_text)
        elif decision.tool_name == "render_openui" and not failed and self._retrieved_text:
            # Values the user wrote are observations too, e.g. their sales against a benchmark.
            unretrieved = _openui_unretrieved_chart_values(
                decision.arguments, [*self._retrieved_text, *(self._user_text or ())]
            )
            if unretrieved:
                failed = True
                result_text = (
                    "Error: render_openui program rejected: chart values "
                    + ", ".join(unretrieved[:8])
                    + " do not appear in this turn's search results or the user's messages. "
                    "Chart only retrieved or user-supplied observations with their own dates and "
                    "leave the rest out (or use a Table), "
                    "compute derived values with expressions, and never estimate missing points. "
                    "Call render_openui again with a corrected ui argument."
                )
        if (
            failed
            and decision.tool_name == "render_openui"
            and decision.tool_name in self._one_shot_tools
            and decision.tool_name not in self._client_tool_names
        ):
            self._openui_rejections += 1
            if self._openui_rejections >= _OPENUI_MAX_REJECTIONS:
                self._completed_one_shot_tools.add(decision.tool_name)
                result_text = (
                    result_text.partition(" Call render_openui again")[0]
                    + " The repair attempt was used. Answer briefly in text."
                )
        # Sticky for the batch: a parallel call that succeeds does not unblock the user.
        self._awaiting_user = self._awaiting_user or awaits_user(result_text)
        result_text = self._cap_result(result_text, decision.tool_name)
        address = decision.arguments.get("url") if decision.tool_name == "web_search" else None
        # The end of a page read on from "start" is not all of it.
        if address and not failed and "start" not in decision.arguments:
            if _CUT_RESULT.search(result_text):
                # What a cut page shows depends on the words, so it answers only for its own.
                if self._whole_pages.pop(address, None):
                    own_key = canonical_tool_call_key(decision.tool_name, decision.arguments)
                    decision = replace(decision, key = own_key)
            else:
                self._whole_pages[address] = decision.key
        output = hash(result_text) if decision.output is None else decision.output
        outcome = (decision.key, output)
        # A reworded search is another call each time, so only the note on its result tells.
        stale_search = decision.tool_name in RAG_SEARCH_TOOLS and strip_result_for_model(
            result_text, decision.tool_name
        ).endswith(RAG_STALE_SEARCH_NUDGE)
        asks = decision.tool_name == ASK_USER_TOOL_NAME
        # Another wording of a question that is not shown is no new work either.
        not_shown = asks and not failed and not result_text.startswith(ASK_USER_SHOWN)
        stale = stale_search or not_shown
        may_change = decision.tool_name == "edit_file" or (
            decision.tool_name.startswith(_MCP_TOOL_PREFIX) and not reads_only(decision.tool_name)
        )
        waited = decision.waited and not _looks_up(decision.tool_name)
        own_work = may_change or repeatable(decision.tool_name) or waited
        if not (own_work or stale or failed):
            result_text = self._note_same_content(decision, result_text)
        elif not stale and outcome not in self._outcomes:
            self._contents.clear()
        if not stale and outcome not in self._outcomes:
            self._outcomes.add(outcome)
            self._failed_again = self._nothing_new = 0
            if self._ended_by_refusal:
                self._force_final_answer = self._ended_by_refusal = False
        else:
            self._nothing_new += 1
            self._failed_again += stale or (failed and not decision.waited)
            self._force_final_answer = (
                self._force_final_answer
                or self._failed_again >= _SAME_FAILURES
                or self._nothing_new >= _SAME_RESULTS
            )
        if failed:
            error = (decision.tool_name, output)
            self._same_errors += error in self._errors and not decision.waited
            self._errors.add(error)
            self._force_final_answer = self._force_final_answer or self._same_errors >= _SAME_ERRORS
        elif not self._nothing_new:
            self._same_errors = 0
        if not failed:
            self._media_refused, self._media_refused_before = set(), set()
            self._media_repeated = self._media_gave_up = False
        elif makes_media(decision.tool_name):
            decision.provenance["model_suffix"] = MEDIA_ERROR_NUDGE
            if self._media_refused_again(decision, output, result_text):
                decision.provenance["model_suffix"] += MEDIA_GIVES_UP_NOTE
        self._history.append(
            _ToolCallRecord(
                key = decision.key,
                is_error = failed,
                executed = True,
                action = decision.action,
            )
        )
        # One rerun per piece of new work, not per call: `read, edit, read, edit` would apply the edit twice.
        if _reruns_after_new_work(decision.tool_name):
            # A repeatable writer (an unseeded generator) makes something new on every run.
            if not reads_only(decision.tool_name) and (
                decision.key not in self._workspace_ran or repeatable(decision.tool_name)
            ):
                self._workspace_ran.add(decision.key)
                self._workspace_novel += 1
            stale = {
                key
                for key in self._successful_keys
                if _reruns_after_new_work(name := key.partition(":")[0])
                and (
                    self._workspace_novel_at.get(key, 0) < self._workspace_novel
                    # A repeated command ran for real: what it wrote can be read again, never written.
                    or (decision.tool_name in _SANDBOX_TOOLS and reads_only(name))
                )
            }
            self._successful_keys -= stale
            for key in stale:
                self._duplicate_noop_counts.pop(key, None)
                self._same_output.pop(key, None)
            if decision.tool_name in _SANDBOX_TOOLS:
                self._duplicate_noop_counts.pop(decision.key, None)
                last, times = self._same_output.get(decision.key, (None, 0))
                if decision.waited:
                    self._same_output.clear()
                new = output != last
                self._new_outputs += new
                self._same_output[decision.key] = (
                    output,
                    1 if new else times + (not decision.waited),
                )
            self._workspace_novel_at[decision.key] = self._workspace_novel
        completion = ToolCallCompletion(
            decision = decision,
            result = result_text,
            is_error = failed,
            executed = True,
        )
        self._unsent.discard(decision.key)
        if self._rerun_grant.get(decision.key) == decision.tool_call_id:
            self._reran[decision.key] = self._progress()
        if not failed and not not_shown:
            self._successful_keys.add(decision.key)
            self._results[decision.key] = completion.model_message()
            if self._mcp_search and decision.tool_name == MCP_TOOL_SEARCH_NAME:
                names = {
                    _tool_name_from_schema(spec)
                    for spec in _mcp_tool_search_specs(result_text)
                    if isinstance(spec, Mapping)
                } - {None, ""}
                self._allowed_tool_names |= names
                if self._mcp_found is not None and names <= self._mcp_found:
                    self.release_mcp_listing = True
                self._mcp_found = names | (self._mcp_found or set())
            elif decision.tool_name.startswith(MCP_TOOL_PREFIX):
                # Also while the catalog is listed in full, for a later turn that defers it.
                self._remember_mcp_tools([decision.tool_name])
            if decision.tool_name in self._one_shot_tools:
                self._completed_one_shot_tools.add(decision.tool_name)
            if asks:
                self._asked_user = True
        return completion

    def _same_refusals(self) -> bool:
        return {m for m, _ in self._media_refused} == {m for m, _ in self._media_refused_before}

    def _media_only_repeats(self) -> bool:
        return self._media_refused <= self._media_refused_before or (
            self._same_refusals() and self._media_refusals >= _MEDIA_CORRECTIONS
        )

    def _media_refused_again(self, decision: ToolCallDecision, output: int, text: str) -> bool:
        settings = {
            k: v for k, v in decision.arguments.items() if k not in _MEDIA_WORDING or k in text
        }
        self._media_refused.add((output, canonical_tool_call_key(decision.tool_name, settings)))
        # A later call of the batch may still work, so only a second batch of repeats ends before it.
        ends_batch = self._batch_last_id in (None, "", decision.tool_call_id)
        self._media_gave_up = self._media_only_repeats() and (ends_batch or self._media_repeated)
        return self._media_gave_up

    def _note_same_content(self, decision: ToolCallDecision, text: str) -> str:
        from core.inference.tools import _split_frontend_suffix  # import cycle

        body, suffix = _split_frontend_suffix(text, decision.tool_name)
        output = hash(body) if decision.output is None else decision.output
        short = len(body) < _CONTENT_CHARS
        if short and not _looks_up(decision.tool_name):
            if (decision.key, output) not in self._outcomes:
                self._contents.clear()
            return text
        # Another file or picture is new work, but not a web search's: rewording finds new ones beside the same hits.
        files = suffix if decision.tool_name in _SANDBOX_TOOLS else suffix.partition(MCP_IMAGES)[2]
        output = hash((output, files))
        before = next((key for key, seen in reversed(self._contents) if seen == output), None)
        in_a_row = bool(self._contents) and self._contents[-1][1] == output
        self._contents.append((decision.key, output))
        if before == decision.key:
            return text
        self._same_contents = self._same_contents + 1 if before else 1
        self._same_content = self._same_content + 1 if before and in_a_row else 1
        if self._same_contents >= _SAME_CONTENTS:
            self._force_final_answer = True
        elif self._same_content in _SAME_CONTENT_NOTES and not (short or decision.waited):
            return f"{body}\n\n{_same_content_note(decision.tool_name, self._same_content)}{suffix}"
        return text

    def record_refusal(
        self,
        reason: str | None,
        key: str = "",
    ) -> None:
        from state.tool_approvals import DECISION_UNATTENDED

        if key and reason != DECISION_UNATTENDED:
            self._declined[key] += 1
            if self._declined[key] >= _SAME_FAILURES:
                self._force_final_answer = True
        if reason != DECISION_UNATTENDED or self._refused_batch or self._force_final_answer:
            return
        self._refused_batch = True
        self._failed_again += 1
        self._ended_by_refusal = self._failed_again >= _SAME_FAILURES
        self._force_final_answer = self._ended_by_refusal

    def picture_not_shown(self, decision: ToolCallDecision, shown_tool: str) -> None:
        """Lets the call rerun, but only once if another tool's picture, which can repeat, took its place."""
        if shown_tool != "view_image":
            if decision.key in self._shown_later:
                return
            self._shown_later.add(decision.key)
        self._successful_keys.discard(decision.key)

    def _remember_mcp_tools(self, names) -> None:
        if not names:
            return
        try:
            from core.inference.tools import mcp_record_loaded_tools  # import cycle
            mcp_record_loaded_tools(self._thread_id, names)
        except Exception:  # remembering for later turns must never break this one
            pass

    def _cap_result(self, text: str, tool_name: str | None) -> str:
        from core.inference.tools import (  # import cycle
            _hard_cap_chars,
            _split_frontend_suffix,
            cap_tool_text,
        )

        if len(text) <= _hard_cap_chars():
            return text
        body, suffix = _split_frontend_suffix(text, tool_name)
        capped = cap_tool_text(
            body,
            session_id = self._session_id,
            thread_id = self._thread_id,
            readers = frozenset(self._allowed_tool_names),
        )
        return text if capped is body else capped + suffix

    def _wrong_name_result(self, tool_name: str) -> str:
        if self._wrong_name_batch != self._batch_start:
            self._wrong_name_batch = self._batch_start
            self._wrong_name_replies += not self._batch_names_a_tool
        names = [
            name
            for tool in self._tools
            if (name := _tool_name_from_schema(tool))
            and name not in self._completed_one_shot_tools | self._withdrawn_tools
        ]
        if not names or self._wrong_name_replies >= _MAX_WRONG_NAME_REPLIES:
            self._force_final_answer = True
            names = []
        return _noop_result("disabled", tool_name, tool_names = names)

    def record_noop(self, decision: ToolCallDecision) -> ToolCallCompletion:
        together = self._batch_start is not None and any(
            call.key == decision.key for call in self._history[self._batch_start :]
        )
        self._history.append(
            _ToolCallRecord(
                key = decision.key,
                is_error = False,
                executed = False,
                action = decision.action,
            )
        )
        result = decision.noop_result
        if decision.action == "duplicate":
            # Twice in one reply: the model has not seen the first one's result, so it ignored nothing.
            duplicate_count = self._duplicate_noop_counts.get(decision.key, 0) + (not together)
            self._duplicate_noop_counts[decision.key] = duplicate_count
            if duplicate_count >= self._duplicate_noop_limit:
                self._force_final_answer = True
        elif decision.action == "render_html_repeat":
            self._force_final_answer = True
        elif decision.action == "disabled":
            result = self._wrong_name_result(decision.tool_name)
        elif decision.action == "schema_needed":
            self.release_mcp_listing = True
        elif decision.action == "quoted":
            earlier = self._history[: self._batch_start]
            if any(call.action == "quoted" and call.key == decision.key for call in earlier):
                self._force_final_answer = True
        # After the rounds end any repeat is final, so a later call in the batch cannot offer a tool again.
        if decision.action == "duplicate" and self._force_final_answer:
            result = _noop_result("duplicate", decision.tool_name, final = True)
        if decision.action == "duplicate":
            keys, _ = self._duplicate_notes.setdefault(
                result,
                (
                    set(),
                    _noop_result(
                        "duplicate",
                        decision.tool_name,
                        final = self._force_final_answer,
                        result_shown = False,
                    ),
                ),
            )
            keys.add(decision.key)
        return ToolCallCompletion(
            decision = decision,
            result = result,
            is_error = False,
            executed = False,
        )
