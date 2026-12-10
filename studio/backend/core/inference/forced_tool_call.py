# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A forced or required ``tool_choice`` on MLX, decoded under a grammar as llama-server forces one:
an optional thought, then the call (or calls) in the model's own markup, with typed arguments held
to the tool's schema. No text before the call: with room for it a model can write prose until its
token limit, since the grammar never lets it stop. A template whose own rendering of a call the
grammar rejects gets no constraint."""

import itertools
import json
import re
from dataclasses import dataclass
from typing import Optional

from loggers import get_logger

logger = get_logger(__name__)


@dataclass(frozen = True)
class ForcedToolCall:
    """The reply must call one of ``tools``; several calls only when ``parallel``."""

    tools: tuple
    parallel: bool = True


def pick_forced_tools(
    names,
    tools,
    parallel: bool = True,
) -> Optional[ForcedToolCall]:
    wanted = set(names or ())
    chosen = tuple(
        tool
        for tool in tools or ()
        if isinstance(tool, dict)
        and isinstance(tool.get("function"), dict)
        and tool["function"].get("name") in wanted
    )
    return ForcedToolCall(chosen, bool(parallel)) if chosen else None


def build_forced_call_constraint(
    forced: ForcedToolCall,
    tokenizer,
    prompt,
    *,
    reasoning_markers = None,
    reply_keeps_special_tokens: bool = False,
):
    """The constraint for ``forced``, or None (an unforced turn) when llguidance is missing, the
    model's call markup has no grammar here, its template renders no call or writes one in a layout
    the grammar does not take, the grammar cannot be bound to its tokenizer, or it does not compile."""
    from core.inference.chat_template_helpers import prompt_opens_reasoning_channel
    from core.inference.grammar_constraint import (
        LLGUIDANCE_AVAILABLE,
        GrammarConstraint,
        _llg,
        _reasoning_markers,
        _unwrap_hf_tokenizer,
    )

    if not LLGUIDANCE_AVAILABLE:
        return None
    inner = _unwrap_hf_tokenizer(tokenizer)
    call = _CALL_FORMATS.get(_call_format(tokenizer))
    refusal = (
        "no grammar for its call markup"
        if call is None
        else _layout_refusal(tokenizer, inner, call)
    )
    if refusal:
        logger.info("tool_choice is not enforced on this model: %s", refusal)
        return None
    markers = _reasoning_markers(tokenizer, reasoning_markers)
    in_reasoning = bool(markers) and prompt_opens_reasoning_channel(prompt, markers)
    thinking_off = (prompt or "").rstrip().endswith(markers[1]) if markers else True
    if not in_reasoning and (
        thinking_off or not any(markers[0] in t for t in _templates(tokenizer))
    ):
        # No thought to offer: thinking is off (the template closed an empty one), or it never reasons.
        markers = ()
    for typed in (True, False):
        try:
            grammar = _Grammar(inner).build(call, forced, markers, in_reasoning, typed)
        except Exception:
            logger.debug("Forced tool call grammar failed to build", exc_info = True)
            continue
        error = _llg.LLMatcher.validate_grammar(grammar)
        if not error:
            logger.info(
                "Guided decoding active: a call to %s",
                ", ".join(tool["function"]["name"] for tool in forced.tools),
            )
            return GrammarConstraint(
                grammar,
                tokenizer,
                # A forced turn may think first, so it decodes as an unconstrained tool turn.
                allows_reasoning = True,
                strips_special_tokens = not reply_keeps_special_tokens,
            )
        logger.debug("Forced tool call grammar rejected (typed=%s): %s", typed, error)
    logger.warning("tool_choice cannot be enforced on this model: its call grammar did not compile")
    return None


def _templates(tokenizer) -> list:
    from core.inference.chat_template_helpers import _template_strings, _tokenizer_objects
    owners = [*_tokenizer_objects(tokenizer), getattr(tokenizer, "_tokenizer", None)]
    return [
        body
        for owner in owners
        if owner is not None
        for body in _template_strings(getattr(owner, "chat_template", None))
    ]


def _call_format(tokenizer) -> Optional[str]:
    from core.inference.engine_adapters import tool_parser_for_template
    formats = {tool_parser_for_template(body, "vllm") for body in _templates(tokenizer)} - {None}
    return formats.pop() if len(formats) == 1 else None


_TAG = re.compile(r"(<[^<>\s]+>)")


class _Grammar:
    """Lark rules for llguidance. An added token is referenced by id: llguidance never matches one
    as text."""

    # Bounded: unbounded whitespace is a way to put the call off for good.
    SPACE = "/[ \\n]{1,4}/?"

    def __init__(self, tokenizer):
        self._tokenizer = tokenizer
        self._added = getattr(tokenizer, "added_tokens_decoder", None) or {}
        self._rules = []

    def build(self, call, forced, markers, in_reasoning, typed) -> str:
        opener = self.lit("<tool_call>")
        space = self.SPACE
        if in_reasoning:
            head = f"{self.until(markers[1])} {space}"
        else:
            head = ""
            if markers and self._token_id(markers[0]) is not None:
                self._rules.append(f"think: {self.lit(markers[0])} {self.until(markers[1])}")
                head = f"(think {space})?"
        bodies = [call(self, tool, typed) for tool in forced.tools]
        self._rules.append("body: " + " | ".join(bodies))
        more = f" ({space} {opener} body)*" if forced.parallel else ""
        # Some templates end a call with a newline before the end of turn.
        start = f"start: {head} {opener} body{more} {space}"
        return "%llguidance {}\n" + "\n".join([start, *self._rules]) + "\n"

    def lit(self, text: str) -> str:
        parts = []
        for piece in _TAG.split(text):
            if piece:
                token = self._token_id(piece)
                parts.append(
                    f"<[{token}]>" if token is not None else json.dumps(piece, ensure_ascii = False)
                )
        return " ".join(parts)

    def json(self, schema, typed: bool) -> str:
        name = f"json_{len(self._rules)}"
        if not typed or not isinstance(schema, dict):
            schema = {"type": "object"}
        # oneOf as anyOf, or llguidance refuses the schema and every forced tool loses its typing.
        schema = {
            **schema,
            "x-guidance": {"coerce_one_of": True, **(schema.get("x-guidance") or {})},
        }
        # Not sort_keys: %json holds keys to the schema's order, which is the order the model saw.
        self._rules.append(f"{name}: %json {json.dumps(schema)}")
        return name

    def until(self, marker: str) -> str:
        """Any text, then ``marker``, ending at its first occurrence."""
        name = f"UNTIL_{len(self._rules)}"
        pieces = _TAG.split(marker)
        # A closer ending in an added token: text cannot hold that token, so the text just ends there.
        token = self._token_id(pieces[-2]) if len(pieces) > 1 and not pieces[-1] else None
        if token is not None:
            text = self._regex(marker[: -len(pieces[-2])])
            if text:
                self._rules.append(f"{name}: /(.|\\n)*{text}/")
                return f"{name} <[{token}]>"
            self._rules.append(f"{name}: /(.|\\n)+/")
            return f"{name}? <[{token}]>"
        rx = self._regex(marker)
        # One lexeme with its closer: a separate literal would lose the race to a greedy text lexeme.
        self._rules.append(f"{name}: /(.|\\n)*{rx}/ & ~/(.|\\n)*{rx}(.|\\n)+/")
        return name

    @staticmethod
    def _regex(text: str) -> str:
        return "".join("\\n" if ch == "\n" else re.escape(ch).replace("/", "\\/") for ch in text)

    def _token_id(self, text: str) -> Optional[int]:
        if not self._added:
            return None
        try:
            ids = self._tokenizer.encode(text, add_special_tokens = False)
        except Exception:
            return None
        return ids[0] if len(ids) == 1 and ids[0] in self._added else None


_NL = "\n"


def _hermes_call(g: _Grammar, tool: dict, typed: bool) -> str:
    name = json.dumps(tool["function"]["name"], ensure_ascii = False)
    params = tool["function"].get("parameters")
    # Arguments are an object even when the schema leaves its type out.
    args = g.json({"type": "object", **params} if isinstance(params, dict) else None, typed)
    # Spacing differs across templates in the Hermes family (none, a space, a newline).
    parts = [*map(g.lit, ("{", '"name":', name, ",", '"arguments":')), args, g.lit("}")]
    return " ".join(f"{g.SPACE} {part}" for part in [*parts, g.lit("</tool_call>")])


def _qwen_xml_call(g: _Grammar, tool: dict, typed: bool) -> str:
    function = tool["function"]
    properties = (function.get("parameters") or {}).get("properties")
    params = []
    for name, schema in (properties if isinstance(properties, dict) else {}).items():
        opening = g.lit(f"<parameter={name}>\n")
        kind = schema.get("type") if isinstance(schema, dict) else None
        kinds = set(kind) if isinstance(kind, list) else {kind}
        # Anything that may be a string is raw text, as the parser reads it; other values are JSON.
        if typed and not kinds & {None, "string"}:
            closer = g.lit(_NL + "</parameter>" + _NL)
            params.append(f"{opening} {g.json(schema, True)} {closer}")
        else:
            params.append(f"{opening} {g.until(_NL + '</parameter>')} {g.lit(_NL)}")
    head = g.lit(f"\n<function={function['name']}>\n")
    rest = f"({' | '.join(params)})*" if params else ""
    return f"{head} {rest} {g.lit('</function>' + _NL + '</tool_call>')}"


_CALL_FORMATS = {"hermes": _hermes_call, "qwen3_coder": _qwen_xml_call}
_PROBE = {
    "type": "function",
    "function": {"name": "get_weather", "parameters": {"properties": {"city": {"type": "string"}}}},
}


def _layout_refusal(tokenizer, inner, call) -> Optional[str]:
    """Why the grammar cannot take a call as this model's own chat template writes it, if it cannot."""
    from core.inference.grammar_constraint import _cached_ll_tokenizer, _llg

    written = _own_rendered_call(tokenizer, inner)
    if written is None:
        return "its chat template renders no call to check the grammar against"
    try:
        grammar = _Grammar(inner).build(call, ForcedToolCall((_PROBE,)), (), False, True)
        # Raises for a tokenizer llguidance cannot read (a slow one), which the decode could not bind.
        matcher = _llg.LLMatcher(_cached_ll_tokenizer(inner, len(inner)), grammar)
        ids = inner.encode(written, add_special_tokens = False)
        if all(matcher.consume_token(i) for i in ids) and matcher.is_accepting():
            return None
        return "its chat template writes calls in a layout the grammar does not take"
    except Exception as exc:
        return f"the call grammar cannot be built or bound to its tokenizer ({exc})"


def _own_rendered_call(tokenizer, inner) -> Optional[str]:
    """A sample call as the template renders it, with the whitespace the template writes after it."""
    from core.inference.chat_template_helpers import _tokenizer_objects

    owners = {id(o): o for o in (*_tokenizer_objects(tokenizer), inner)}.values()
    for owner, arguments in itertools.product(owners, ({"city": "paris"}, '{"city": "paris"}')):
        call = {"type": "function", "function": {"name": "get_weather", "arguments": arguments}}
        messages = [
            {"role": "user", "content": "Weather?"},
            {"role": "assistant", "content": "", "tool_calls": [call]},
        ]
        try:
            text = owner.apply_chat_template(messages, tools = [_PROBE], tokenize = False)
        except Exception:
            continue
        end = text.rfind("</tool_call>")
        start = text.rfind("<tool_call>", 0, max(end, 0))
        if 0 <= start < end and "paris" in text[start:end]:
            after = text[end + len("</tool_call>") :]
            return text[start:end] + "</tool_call>" + after[: len(after) - len(after.lstrip())]
    return None
