# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Structures text tool calls (declared tools only); off: auto_heal_tool_calls=false, UNSLOTH_DISABLE_TOOL_CALL_HEALING=1"""

import bisect
import hashlib
import json
import os
import re
import uuid
from collections.abc import Mapping
from functools import partial
from typing import Any, Callable, NamedTuple, Optional

from core.inference.chat_template_helpers import (
    INLINE_THOUGHT_PAIRS,
    NATIVE_THOUGHT_PAIRS,
    _template_strings,
)
from core.inference.tool_call_parser import (
    _ATTR_FUNC_OPEN_RE,
    _GEMMA_JSON_NUMBER_RE,
    _MINIMAX_INVOKE_CLOSE,
    _MINIMAX_INVOKE_OPEN_RE,
    TOOL_XML_SIGNALS,
    _MinimaxValueIndex,
    _parse_deepseek_tool_calls,
    _parse_glm_tool_calls,
    _parse_kimi_tool_calls,
    _parse_minimax_tool_calls,
)
from core.inference.tool_loop_controller import (
    _read_schema,
    coerce_arguments_by_schema,
    coerce_tool_arguments,
)
from core.tool_healing import (
    _MISTRAL_ARRAY_RE,
    _MISTRAL_BRACKET_RE,
    _THINK_OPEN_RE,
    _THINK_TAG_RE,
    _code_spans,
    _in_code,
    parse_tool_calls_from_text as _parse_text,
)

parse_tool_calls_from_text = partial(_parse_text, client_calls = True, skip_unread = False)

# A loop-only marker here would buffer a streamed call as prose without promoting it.
_HEAL_SIGNALS = (
    "<tool_call>",
    "<|tool_call>",
    "<function=",
    "[TOOL_CALLS]",
    # TML Inkling native call marker, which leaks as text when the server-side parser misses a call.
    "<|content_invoke_tool_json|>",
)


def _has_heal_signal(text: str) -> bool:
    if "<" in text or "[" in text:
        for signal in _HEAL_SIGNALS:
            if signal in text:
                return True
    return False


_HEALING_DISABLED = os.environ.get("UNSLOTH_DISABLE_TOOL_CALL_HEALING", "0") == "1"
_NUDGE_DEFAULT = os.environ.get("UNSLOTH_TOOL_CALL_NUDGE", "0") == "1"


def response_format_constrains_decoding(response_format: Any) -> bool:
    return response_format is not None and response_format != {"type": "text"}


def nudge_enabled(request_flag: Optional[bool], *, response_format: Any = None) -> bool:
    if response_format_constrains_decoding(response_format):
        return False
    return _NUDGE_DEFAULT if request_flag is None else bool(request_flag)


_MAX_PREFIX = max(map(len, _HEAL_SIGNALS)) - 1
_SIGNAL_PREFIXES = frozenset(
    s[:i] for s in _HEAL_SIGNALS for i in range(1, min(len(s), _MAX_PREFIX) + 1)
)
# A suspected tool block longer than this is flushed as text, bounding memory.
_MAX_HOLD_CHARS = 64 * 1024
# Each closer a native block fails to parse at costs a reparse of the whole block.
_MAX_NATIVE_CLOSERS = 16


def heal_gate(
    auto_heal: Optional[bool],
    tools: Optional[list],
    tool_choice: Any = None,
    *,
    response_format: Any = None,
) -> Optional[set]:
    """Declared tool names that may be promoted, so healing never invents a tool; None disables healing."""
    if _HEALING_DISABLED or auto_heal is False:
        return None
    if tool_choice == "none":
        return None
    if response_format_constrains_decoding(response_format):
        return None
    names = set()
    for tool in tools or []:
        if not isinstance(tool, dict):
            continue
        function = tool.get("function")
        if isinstance(function, dict) and isinstance(function.get("name"), str):
            names.add(function["name"])
    if isinstance(tool_choice, dict):
        function = tool_choice.get("function")
        forced = function.get("name") if isinstance(function, dict) else None
        if isinstance(forced, str):
            names &= {forced}
    return names or None


def _tool_schemas_by_name(tools: Optional[list]) -> dict[str, Any]:
    schemas: dict[str, Any] = {}
    for tool in tools or []:
        if not isinstance(tool, dict):
            continue
        function = tool.get("function")
        if not isinstance(function, dict):
            continue
        name = function.get("name")
        if isinstance(name, str):
            schemas[name] = function.get("parameters")
    return schemas


def _string_arg_key_from_schema(schema: Any) -> Optional[str]:
    if not isinstance(schema, dict):
        return None
    properties = schema.get("properties")
    required = schema.get("required")
    if not isinstance(properties, dict) or not isinstance(required, list):
        return None
    required_names = [name for name in required if isinstance(name, str)]
    if len(required_names) != 1:
        return None
    key = required_names[0]

    if key not in properties:
        return None
    prop_schema = properties.get(key)
    if isinstance(prop_schema, dict):
        prop_type = prop_schema.get("type")
        if isinstance(prop_type, list):
            if "string" not in prop_type:
                return None
        elif prop_type is not None and prop_type != "string":
            return None
    return key


def _matches_schema(
    value,
    schema,
    depth = 0,
):
    """Check local argument shapes without fetching references or running client regexes."""
    if not isinstance(schema, dict):
        return schema is not False
    if depth > 32:
        return False
    types = schema.get("type")
    kind = {
        bool: "boolean",
        int: "integer",
        float: "number",
        str: "string",
        dict: "object",
        list: "array",
        type(None): "null",
    }.get(type(value))
    if kind == "number" and value.is_integer():
        kind = "integer"
    if types is not None and not (value is None and schema.get("nullable") is True):
        types = types if isinstance(types, list) else [types]
        if kind not in types and not (kind == "integer" and "number" in types):
            return False
    if isinstance(schema.get("enum"), list) and value not in schema["enum"]:
        return False
    if "const" in schema and value != schema["const"]:
        return False
    if isinstance(value, dict):
        required = schema.get("required")
        if isinstance(required, list) and any(
            isinstance(k, str) and k not in value for k in required
        ):
            return False
        props = schema.get("properties")
        props = props if isinstance(props, dict) else {}
        extra = None if "patternProperties" in schema else schema.get("additionalProperties")
        return all(_matches_schema(v, props.get(k, extra), depth + 1) for k, v in value.items())
    if isinstance(value, list):
        prefix = schema.get("prefixItems")
        prefix = prefix if isinstance(prefix, list) else []
        return all(
            _matches_schema(v, prefix[i] if i < len(prefix) else schema.get("items"), depth + 1)
            for i, v in enumerate(value)
        )
    return True


def _coerce_promoted_arguments(
    raw_args: Any, tool_name: str, tool_schemas: Optional[dict]
) -> Optional[dict]:
    """XML arguments arrive as raw strings, so they are typed to the schema here."""
    parameters = (tool_schemas or {}).get(tool_name)
    properties = parameters.get("properties") if isinstance(parameters, Mapping) else None
    parsed = raw_args
    for _ in range(2):
        if not isinstance(parsed, str):
            break
        try:
            parsed = json.loads(parsed)
        except RecursionError:
            return None
        except ValueError:
            break
    if isinstance(parsed, Mapping):
        args = coerce_arguments_by_schema(parsed, properties, repair = True)
        return args if _matches_schema(args, parameters) else None
    if tool_schemas is not None:
        if not isinstance(raw_args, str) or isinstance(parsed, list):
            return None
        key = _string_arg_key_from_schema(parameters)
        return {key: raw_args} if key and _matches_schema({key: raw_args}, parameters) else None
    coerced = coerce_tool_arguments(raw_args, heal = True, tool_name = tool_name)
    return coerced.arguments


def _promote(
    calls: list,
    allowed_tools: set,
    id_offset: int = 0,
    tool_schemas: Optional[dict] = None,
) -> list:
    """Ambiguous schemas keep the call as text rather than inventing a key for bare string arguments."""
    promoted = []
    for call in calls:
        function = call.get("function") if isinstance(call, dict) else None
        name = function.get("name") if isinstance(function, dict) else None
        if not isinstance(name, str) or name not in allowed_tools:
            continue
        arguments = _coerce_promoted_arguments(function.get("arguments"), name, tool_schemas)
        if arguments is None:
            continue
        promoted.append(
            {
                "id": f"call_{id_offset + len(promoted)}",
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(arguments, ensure_ascii = False),
                },
            }
        )
    return promoted


class NativeToolFormat(NamedTuple):
    """A model's own tool-call block format: llama-server parses it, but in-process output reaches the healer raw."""

    open: str
    close: str
    call: re.Pattern
    parse: Callable[..., list]
    # GLM shares <tool_call> with Hermes; its own blocks have this shape.
    shape: Optional[re.Pattern] = None


def _loaded_arguments(call: dict) -> Any:
    arguments = call["function"].get("arguments")
    try:
        return json.loads(arguments) if isinstance(arguments, str) else arguments
    except ValueError:
        return arguments


def _string_leaves(value: Any):
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for key, item in value.items():
            yield from _string_leaves(key)
            yield from _string_leaves(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _string_leaves(item)


_SEED_OPEN = "<seed:tool_call>"
_FOREIGN_SIGNALS = frozenset({*_HEAL_SIGNALS, *TOOL_XML_SIGNALS, _SEED_OPEN})


def _parse_seed_block(
    block: str,
    *,
    id_offset: int,
    allow_incomplete: bool = True,
) -> list:
    body = block[len(_SEED_OPEN) :]
    calls = parse_tool_calls_from_text(body, id_offset = id_offset, allow_incomplete = allow_incomplete)
    # Strict parsing reads a JSON function body as no arguments, so a disagreement is a misread.
    lenient = parse_tool_calls_from_text(body, id_offset = id_offset, allow_incomplete = True)
    if [_loaded_arguments(c) for c in calls] != [_loaded_arguments(c) for c in lenient]:
        return []
    return calls


def _parse_minimax_block(
    block: str,
    *,
    id_offset: int,
    allow_incomplete: bool = True,
) -> list:
    calls = _parse_minimax_tool_calls(block, id_offset = id_offset, allow_incomplete = allow_incomplete)
    # The parser skips a body it cannot read, so a call with no arguments must have had none.
    inside = _MinimaxValueIndex(block).inside
    invokes = [m for m in _MINIMAX_INVOKE_OPEN_RE.finditer(block) if not inside(m.start())]
    for call, invoke in zip(calls, invokes) if len(calls) == len(invokes) else ():
        close = block.find(_MINIMAX_INVOKE_CLOSE, invoke.end())
        if (
            not _loaded_arguments(call)
            and block[invoke.end() : close if close >= 0 else None].strip()
        ):
            return []
    return calls


_M3_NS = "]<]minimax[>["
_M3_TAG = re.compile(r"\s*" + re.escape(_M3_NS) + r'<([^\s<>/"]+)>')
_M3_INVOKE = re.compile(re.escape(_M3_NS) + r'<invoke name="([^"<>]+)">')
_M3_END = _M3_NS + "</"


def _m3_value(text: str, pos: int, name: str, depth: int, schema) -> Optional[tuple]:
    if depth > 32:
        return None
    if schema is None or schema is True:
        spec, kind = {}, None
    else:
        spec, kind, _ = _read_schema(schema)
        if spec is None:
            return None
    props = spec.get("properties")
    closer = f"{_M3_END}{name}>"
    start = pos
    fields = []
    while tag := _M3_TAG.match(text, pos):
        if depth and kind not in ("array", "object"):
            return None
        key = tag.group(1)
        if kind == "array":
            if key != "item":
                return None
            items = spec.get("items")
            prefix = items if isinstance(items, list) else spec.get("prefixItems")
            if isinstance(prefix, list) and len(fields) < len(prefix):
                child_schema = prefix[len(fields)]
            else:
                child_schema = spec.get("additionalItems") if isinstance(items, list) else items
        else:
            child_schema = (props if isinstance(props, dict) else {}).get(
                key, spec.get("additionalProperties")
            )
        child = _m3_value(text, tag.end(), key, depth + 1, child_schema)
        if child is None:
            return None
        value, pos = child
        fields.append((key, value))
    if depth and not fields:
        end = text.find(_M3_END, start)
        if end < 0 or not text.startswith(closer, end) or _M3_INVOKE.search(text, start, end):
            return None
        if end == start and kind in ("array", "object"):
            return ([] if kind == "array" else {}), end + len(closer)
        raw = text[start:end]
        # M3 renders empty containers like "" and numbers and booleans like their strings.
        if kind is None and (
            raw in ("", "true", "false")
            or (raw[0] in "-0123456789" and _GEMMA_JSON_NUMBER_RE.fullmatch(raw))
        ):
            return None
        return raw, end + len(closer)
    end = _WS_RE.match(text, pos).end()
    if not text.startswith(closer, end):
        return None
    if depth and kind == "array":
        return [value for _, value in fields], end + len(closer)
    args = dict(fields)
    if len(args) != len(fields):
        return None
    return args, end + len(closer)


def _parse_minimax_m3_block(block: str, tool_schemas: Optional[dict]) -> list:
    out = []
    pos = len(_M3_FORMAT.open)
    end = len(block) - len(_M3_FORMAT.close)
    if _ATTR_FUNC_OPEN_RE.search(block, pos, end) or any(
        block.find(marker, pos, end) >= 0 for marker in _FOREIGN_SIGNALS
    ):
        return []
    while invoke := _M3_INVOKE.match(block, _WS_RE.match(block, pos).end()):
        name = invoke.group(1)
        result = _m3_value(block, invoke.end(), "invoke", 0, (tool_schemas or {}).get(name))
        if result is None:
            return []
        args, pos = result
        out.append(
            {
                "id": f"call_{len(out)}",
                "type": "function",
                "function": {"name": name, "arguments": args},
            }
        )
    return out if _WS_RE.match(block, pos).end() == end else []


_M3_FORMAT = NativeToolFormat(
    _M3_NS + "<tool_call>",
    _M3_NS + "</tool_call>",
    _M3_INVOKE,
    _parse_minimax_m3_block,
)


def minimax_m3_format(template: Optional[str]) -> Optional[NativeToolFormat]:
    return _M3_FORMAT if isinstance(template, str) and _M3_NS in template else None


def _parse_glm_block(
    block: str,
    *,
    id_offset: int,
    allow_incomplete: bool = True,
) -> list:
    # Raw, so the client's schema decides a value's type: a string parameter keeps JSON-looking text.
    return _parse_glm_tool_calls(
        block, id_offset = id_offset, allow_incomplete = allow_incomplete, raw_values = True
    )


# Most specific marker first.
_NATIVE_TOOL_FORMATS = (
    (
        "<minimax:tool_call>",
        NativeToolFormat(
            "<minimax:tool_call>",
            "</minimax:tool_call>",
            re.compile(r"<invoke\s"),
            _parse_minimax_block,
        ),
    ),
    (
        _SEED_OPEN,
        NativeToolFormat(
            _SEED_OPEN, "</seed:tool_call>", re.compile("<function="), _parse_seed_block
        ),
    ),
    (
        "<|tool_calls_section_begin|>",
        NativeToolFormat(
            "<|tool_calls_section_begin|>",
            "<|tool_calls_section_end|>",
            re.compile(re.escape("<|tool_call_begin|>")),
            _parse_kimi_tool_calls,
        ),
    ),
    (
        "<｜tool▁calls▁begin｜>",
        NativeToolFormat(
            "<｜tool▁calls▁begin｜>",
            "<｜tool▁calls▁end｜>",
            re.compile("<｜tool▁call▁begin｜>"),
            _parse_deepseek_tool_calls,
        ),
    ),
    (
        "<arg_key>",
        NativeToolFormat(
            "<tool_call>",
            "</tool_call>",
            re.compile("<tool_call>"),
            _parse_glm_block,
            # Anything but arg pairs after the name is a body the parser would skip.
            re.compile(r"<tool_call>\s*[\w.\-]+\s*(?:<arg_key>|</tool_call>)"),
        ),
    ),
)


_FORCED_CALL_OPENERS = {
    "hermes": ('<tool_call>\n{"name":', lambda name: f' {json.dumps(name)}, "arguments":'),
    "qwen3_coder": ("<tool_call>\n<function=", lambda name: f"{name}>\n"),
    "gemma4": ("<|tool_call>call:", lambda name: f"{name}{{"),
}


def forced_call_prefix(names: Optional[set], *templates: Any) -> str:
    """Opening of the model's call markup for a forced tool_choice; empty unless templates with a format agree."""
    from core.inference.engine_adapters import tool_parser_for_template

    parsers = {
        "gemma4" if "<|tool_call>call:" in body else tool_parser_for_template(body, "vllm")
        for template in templates
        for body in _template_strings(template)
    } - {None}
    opener = _FORCED_CALL_OPENERS.get(parsers.pop()) if len(parsers) == 1 else None
    if not names or opener is None:
        return ""
    head, named = opener
    return head + named(next(iter(names))) if len(names) == 1 else head


def native_tool_format(*templates: Any) -> Optional[NativeToolFormat]:
    bodies = [body for template in templates for body in _template_strings(template)]
    for marker, fmt in _NATIVE_TOOL_FORMATS:
        if any(marker in body for body in bodies):
            return fmt
    return None


def _native_block_calls(
    fmt: NativeToolFormat, block: str, allow_incomplete: bool
) -> Optional[list]:
    """The block's calls when each of its call markers parsed to exactly one call."""
    if fmt.shape is not None and not fmt.shape.match(block):
        return None
    try:
        calls = fmt.parse(block, id_offset = 0, allow_incomplete = allow_incomplete)
        leaves = [leaf for call in calls for leaf in _string_leaves(_loaded_arguments(call))]
    except RecursionError:
        return None

    # Markers inside a parsed argument are that argument's data; the rest must be one envelope.
    def bare(count: Callable[[str], int]) -> int:
        return count(block) - sum(map(count, leaves))

    if (
        not calls
        or bare(lambda s: len(fmt.call.findall(s))) != len(calls)
        or bare(lambda s: s.count(fmt.close)) != block.endswith(fmt.close)
        # Other formats' markup is refused even in arguments: decoded text does not locate it.
        or _ATTR_FUNC_OPEN_RE.search(block)
        or any(m in block for m in _FOREIGN_SIGNALS if m != fmt.open and not fmt.call.fullmatch(m))
    ):
        return None
    return calls


_NATIVE_FORMAT_PARSERS = {
    "minimax_m2": "<minimax:tool_call>",
    "minimax-m2": "<minimax:tool_call>",
    "kimi_k2": "<|tool_calls_section_begin|>",
    "deepseek_v3": "<｜tool▁calls▁begin｜>",
    "deepseekv3": "<｜tool▁calls▁begin｜>",
    "glm45": "<arg_key>",
    "glm": "<arg_key>",
}


def native_tool_format_for_parser(parser: Any) -> Optional[NativeToolFormat]:
    marker = _NATIVE_FORMAT_PARSERS.get(parser) if isinstance(parser, str) else None
    return native_tool_format(marker) if marker else None


def _native_block(
    text: str, begin: int, fmt: NativeToolFormat, allow_incomplete: bool
) -> Optional[tuple]:
    close = text.find(fmt.close, begin + len(fmt.open))
    if close < 0:
        calls = _native_block_calls(fmt, text[begin:], True) if allow_incomplete else None
        return None if calls is None else (begin, len(text), calls)
    for _attempt in range(_MAX_NATIVE_CLOSERS):
        end = close + len(fmt.close)
        calls = _native_block_calls(fmt, text[begin:end], False)
        if calls is not None:
            return begin, end, calls
        # An argument may hold the closer, so the block may end at a later one.
        close = text.find(fmt.close, end)
        if close < 0:
            return None
    return None


def _heal_native_text(
    text: str,
    fmt: NativeToolFormat,
    allowed_tools: set,
    tool_schemas: Optional[dict],
    *,
    allow_incomplete: bool,
    start: int = 0,
) -> Optional[tuple[list, dict]]:
    """All or nothing: other-format markup outside the blocks could quote a block that would run."""
    blocks: list = []
    # Markup quoted in a leading JSON answer is data, as on the generic path.
    offset = lead = len(text) - len(text.lstrip())
    try:
        lead = (
            json.JSONDecoder().raw_decode(text, lead)[1] if text.startswith(("{", "["), lead) else 0
        )
    except (ValueError, RecursionError):
        lead = 0
    if fmt is _M3_FORMAT:
        block_end = len(text.rstrip())
        if not text.endswith(fmt.close, 0, block_end):
            return None
        if text.startswith("<mm:think>", offset):
            end = text.find("</mm:think>")
            if end < 0:
                return None
            lead = end + len("</mm:think>")
    pos = lead
    while (begin := text.find(fmt.open, pos)) >= 0:
        think = _THINK_OPEN_RE.search(text, pos, begin)
        if think is not None:
            pos = _THINK_TAG_RE.match(text, think.start()).end()
            continue
        if fmt is _M3_FORMAT:
            if _in_code(_code_spans(text, lead), begin):
                return None
            try:
                calls = fmt.parse(text[begin:block_end], tool_schemas)
            except RecursionError:
                return None
            if not calls:
                return None
            blocks.append((begin, block_end, calls))
            break
        block = _native_block(text, begin, fmt, allow_incomplete)
        if block is None:
            return None
        blocks.append(block)
        pos = block[1]
    if not blocks:
        return None
    bounds = [lead, *(edge for begin, end, _calls in blocks for edge in (begin, end)), len(text)]
    outside = "".join(text[a:b] for a, b in zip(bounds[::2], bounds[1::2]))
    foreign = _FOREIGN_SIGNALS - {fmt.open}
    if any(m in outside for m in foreign) or _ATTR_FUNC_OPEN_RE.search(outside):
        return None
    calls = [call for _begin, _end, block_calls in blocks for call in block_calls]
    promoted = _promote(calls, allowed_tools, tool_schemas = tool_schemas)
    if len(promoted) != len(calls):
        return None
    ids = [call["id"] for call in calls]
    if len(set(ids)) == len(ids):
        # Kimi's functions.NAME:IDX ids replay through its template; generated ones restart per block.
        for call, call_id in zip(promoted, ids):
            call["id"] = call_id
    events: list = []
    sources: dict = {}
    order = iter(promoted)
    pos = start
    for begin, end, block_calls in blocks:
        if text[pos:begin]:
            events.append(("text", text[pos:begin]))
        for index in range(len(block_calls)):
            call = next(order)
            events.append(("tool_call", call))
            # One source per block, so un-promoting every call relays it once.
            sources[call["id"]] = "" if index else text[begin:end]
        pos = end
    if text[pos:]:
        events.append(("text", text[pos:]))
    return events, sources


def heal_openai_message_events(
    msg: dict,
    allowed_tools: set,
    tools: Optional[list] = None,
    allow_incomplete: bool = True,
    native: Optional[NativeToolFormat] = None,
) -> Optional[list]:
    if not isinstance(msg, dict) or msg.get("tool_calls"):
        return None
    content = msg.get("content")
    if not isinstance(content, str):
        return None
    prefix = []
    native_closers = _leading_thought_closers(content.lstrip(), NATIVE_THOUGHT_PAIRS)
    if native_closers:
        end = _thought_end(content, native_closers)
        if not end:
            return None
        prefix = [("text", content[:end])]
        content = content[end:]
    if native is not None:
        tool_schemas = _tool_schemas_by_name(tools) if tools is not None else None
        healed = _heal_native_text(
            content, native, allowed_tools, tool_schemas, allow_incomplete = allow_incomplete
        )
        return prefix + healed[0] if healed else None
    if not _has_heal_signal(content):
        return None
    parsed, spans = parse_tool_calls_from_text(content, allow_incomplete = True, with_spans = True)
    # A strict parse alone would promote calls quoted inside a rejected unfinished call.
    closed = (
        None
        if allow_incomplete
        else set(parse_tool_calls_from_text(content, allow_incomplete = False, with_spans = True)[1])
    )
    tool_schemas = _tool_schemas_by_name(tools) if tools is not None else None
    events: list = prefix
    pos = 0
    call_count = 0
    for call, (start, end) in zip(parsed, spans):
        promoted = (
            _promote([call], allowed_tools, id_offset = call_count, tool_schemas = tool_schemas)
            if closed is None or (start, end) in closed
            else None
        )
        if promoted:
            if content[pos:start]:
                events.append(("text", content[pos:start]))
            events.append(("tool_call", promoted[0]))
            call_count += 1
        else:
            events.append(("text", content[pos:end]))
        pos = end
    if not call_count:
        return None
    if content[pos:]:
        events.append(("text", content[pos:]))
    return events


def client_tool_call_id(call_id: str) -> str:
    """Generated call_N ids restart every reply; a client must not see one reused in a conversation."""
    return (
        f"call_{uuid.uuid4().hex}"
        if call_id.startswith("call_") and call_id[5:].isdigit()
        else call_id
    )


def has_separate_reasoning(fields: dict) -> bool:
    return isinstance(fields.get("reasoning_content"), str) or isinstance(
        fields.get("reasoning"), str
    )


def heal_openai_message(
    msg: dict,
    allowed_tools: set,
    tools: Optional[list] = None,
    allow_incomplete: bool = True,
    native: Optional[NativeToolFormat] = None,
    *,
    prefilled_thought_closers: tuple[str, ...] = (),
) -> bool:
    """Edits in place; only promoted calls' markup is removed, undeclared calls stay byte-intact."""
    original = msg
    reasoning_prefix = ""
    if (
        prefilled_thought_closers
        and isinstance(msg, dict)
        and not has_separate_reasoning(msg)
        and isinstance(msg.get("content"), str)
    ):
        end = _thought_end(msg["content"], prefilled_thought_closers)
        if end == 0:
            return False
        reasoning_prefix = msg["content"][:end]
        msg = {**msg, "content": msg["content"][end:]}
    events = heal_openai_message_events(msg, allowed_tools, tools, allow_incomplete, native)
    if not events:
        return False
    calls = [value for kind, value in events if kind == "tool_call"]
    content = "".join(value for kind, value in events if kind == "text").strip()
    original["tool_calls"] = calls
    # OpenAI requires content = null on a pure tool-call turn.
    original["content"] = (reasoning_prefix + content) or None
    return True


def _earliest_signal(buffer: str) -> int:
    best = -1
    for signal in _HEAL_SIGNALS:
        index = buffer.find(signal)
        if index >= 0 and (best < 0 or index < best):
            best = index
    return best


def _closed_signal_span(buffer: str) -> Optional[tuple[int, int]]:
    spans = []
    for open_tag, close_tag in (
        ("<tool_call>", "</tool_call>"),
        ("<|tool_call>", "<tool_call|>"),
        ("<function=", "</function>"),
    ):
        start = buffer.find(open_tag)
        if start < 0:
            continue
        end = buffer.find(close_tag, start)
        if end >= 0:
            spans.append((start, end + len(close_tag)))
    return min(spans, key = lambda span: span[0]) if spans else None


def _inside_open_wrapper(buffer: str, start: int) -> bool:
    for open_tag, close_tag in (("<tool_call>", "</tool_call>"), ("<|tool_call>", "<tool_call|>")):
        opened = buffer.rfind(open_tag, 0, start)
        if opened >= 0 and buffer.find(close_tag, opened) < 0:
            return True
    return False


# A strict parse needs one of these close tags, or else a balanced Mistral or rehearsal bracket call.
_STRICT_CLOSE_TOKENS = ("</tool_call>", "<|end_message|>", "<tool_call|>", "</function>")
_CALLS_TAG = "[TOOL_CALLS]"
_ARGS_TAG = "[ARGS]"
_WS_RE = re.compile(r"\s*")
# A rehearsal name[ARGS] needs a name character right before the tag.
_NAME_CHAR_RE = re.compile(r"[\w-]")
_SPAN_SKIP_RE = re.compile(r'[^"{}\\]*')
_STRING_SKIP_RE = re.compile(r'[^"\\]*')
_BRACKET_SKIP_RE = re.compile(r'[^"\[\]{}]*')


def _resume_json_span(text: str, state: list) -> Optional[int]:
    """Resumes _balanced_json_span from state (i, depth, in_string, escape) over appended text."""
    i, depth, in_string, escape = state
    n = len(text)
    while i < n:
        if escape:
            escape = False
            i += 1
            continue
        i = (_STRING_SKIP_RE if in_string else _SPAN_SKIP_RE).match(text, i).end()
        if i >= n:
            break
        ch = text[i]
        if ch == "\\":
            escape = True
        elif in_string:
            in_string = False
        elif ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        else:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    state[:] = (i, depth, in_string, escape)
    return None


def _resume_bracket_end(text: str, state: list) -> Optional[int]:
    """Resumes _balanced_bracket_end from state; a string escape at the end of the text waits for more."""
    i, depth, in_string, _escape = state
    n = len(text)
    while i < n:
        if in_string:
            i = _STRING_SKIP_RE.match(text, i).end()
            if i >= n:
                break
            if text[i] == "\\":
                if i + 1 >= n:
                    break
                i += 2
                continue
            in_string = False
            i += 1
            continue
        i = _BRACKET_SKIP_RE.match(text, i).end()
        if i >= n:
            break
        ch = text[i]
        if ch == '"':
            in_string = True
        elif ch in "[{":
            depth += 1
        else:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    state[:] = (i, depth, in_string, False)
    return None


class _StrictParseGate:
    """False only when a strict parse of the held, append-only buffer is provably empty."""

    __slots__ = ("_buf", "_closer", "_calls", "_args", "_scans", "_brace_close", "_any_close")

    def __init__(self) -> None:
        self._reset()

    def _reset(self) -> None:
        self._buf = ""
        self._closer = False
        self._calls: list = []
        self._args: list = []
        # (open index, is array) -> resumable scan state, or the close index once balanced.
        self._scans: dict = {}
        # Last "}" and last "]" or "}": an opener after them cannot balance yet.
        self._brace_close = -1
        self._any_close = -1

    def release(self) -> None:
        if self._buf:
            self._reset()

    def may_parse(self, buffer: str) -> bool:
        prev_len = len(self._buf)
        if not buffer.startswith(self._buf):
            self._reset()
            prev_len = 0
        self._buf = buffer
        if self._closer:
            return True
        for token in _STRICT_CLOSE_TOKENS:
            # Back off so a token split across chunks is still found.
            if buffer.find(token, max(0, prev_len - len(token) + 1)) >= 0:
                self._closer = True
                return True
        for tag, found in ((_CALLS_TAG, self._calls), (_ARGS_TAG, self._args)):
            pos = buffer.find(tag, max(0, prev_len - len(tag) + 1))
            while pos >= 0:
                if found is self._calls or (pos and _NAME_CHAR_RE.match(buffer, pos - 1)):
                    found.append(pos)
                pos = buffer.find(tag, pos + len(tag))
        if not self._calls and not self._args:
            return False
        brace_close = buffer.rfind("}", prev_len)
        if brace_close >= 0:
            self._brace_close = brace_close
        brace_close = self._brace_close
        any_close = max(buffer.rfind("]", prev_len), brace_close, self._any_close)
        self._any_close = any_close
        # Regexes rerun because a match at the tail can still change.
        opens = []
        calls = self._calls
        for pos in calls[: bisect.bisect_right(calls, any_close)]:
            m = _MISTRAL_BRACKET_RE.match(buffer, pos)
            if m is not None and m.end() < brace_close:
                opens.append((m.end(), False))
            m = _MISTRAL_ARRAY_RE.match(buffer, pos)
            if m is not None and m.end() < any_close:
                opens.append((m.end(), True))
        args = self._args
        for pos in args[: bisect.bisect_right(args, brace_close)]:
            brace = _WS_RE.match(buffer, pos + len(_ARGS_TAG)).end()
            if brace < brace_close and buffer.startswith("{", brace):
                opens.append((brace, False))
        scans = self._scans
        for key in opens:
            state = scans.get(key)
            if state is None:
                state = scans[key] = [key[0], 0, False, False]
            elif not isinstance(state, list):
                return True
            end = (_resume_bracket_end if key[1] else _resume_json_span)(buffer, state)
            if end is not None:
                scans[key] = end
                return True
        return False


def _partial_signal_suffix(buffer: str) -> int:
    # Only the first character of a generic marker can be '<' or '['.
    start = max(buffer.rfind("<", -_MAX_PREFIX), buffer.rfind("[", -_MAX_PREFIX))
    return len(buffer) - start if start >= 0 and buffer[start:] in _SIGNAL_PREFIXES else 0


class StreamToolCallHealer:
    """Withholds only a trailing partial signal or a suspected tool block; a false alarm is flushed verbatim."""

    def __init__(
        self,
        allowed_tools: set,
        tools: Optional[list] = None,
        native: Optional[NativeToolFormat] = None,
        skip_leading_think: bool = False,
        prefilled_thought_closers: tuple[str, ...] = (),
        only_at_end: bool = False,
        asks_again: bool = False,
    ) -> None:
        """only_at_end: the server sends real calls, so a call with text after it is an example.
        asks_again: the caller's own loop asks for an unreadable call again, a client could not."""
        self._asks_again = asks_again
        self._only_at_end = only_at_end
        self._at_end: list = []
        self._allowed = set(allowed_tools)
        self._think = LeadingThinkGate(prefilled_thought_closers) if skip_leading_think else None
        # With a native format, text from its first opener is held to the end and healed whole.
        self._native = native
        self._relayed: Optional[str] = ""

        self._tool_schemas = _tool_schemas_by_name(tools) if tools is not None else None
        self._buffer = ""
        self._holding = False
        self._id_offset = 0
        # Promotion is destructive; keep spans so a discarded call can return the model's words.
        self._promoted_spans: dict[str, str] = {}
        self._strict_gate = _StrictParseGate()
        # Set once upstream sends structured delta.tool_calls, so healing stops.
        self.dormant = False

    @property
    def healed(self) -> bool:
        return self._id_offset > 0

    def promoted_source(self, call_id: str) -> str:
        """Only for un-promoting: relaying it next to the call would double the output."""
        return self._promoted_spans.get(call_id, "")

    def structured_tool_call_seen(self) -> list:
        """Go dormant; flush anything held so no text is swallowed."""
        self.dormant = True
        self._strict_gate.release()
        lead = ""
        if self._think is not None:
            lead, self._think = "".join(text for _, text in self._think.flush()), None
        held, self._buffer, self._holding = lead + self._buffer, "", False
        return self._end_hold([("text", held)] if held else [])

    def feed(self, text: str) -> list:
        if self._think is None:
            return self._hold_calls(self._feed_answer(text))
        return self._hold_calls(self._feed_gated(self._think.feed(text)))

    def _release_calls(self) -> list:
        held, self._at_end = self._at_end, []
        return [
            ("text", self._promoted_spans.pop(value["id"], "") if kind == "tool_call" else value)
            for kind, value in held
        ]

    def _hold_calls(self, events: list) -> list:
        if not self._only_at_end:
            return events
        out: list = []
        for kind, value in events:
            if kind == "tool_call" or (self._at_end and (kind == "markup" or not value.strip())):
                self._at_end.append((kind, value))
                continue
            if kind == "text":
                out += self._release_calls()
            out.append(("text", value))
        return out

    def separate_reasoning_seen(self) -> None:
        if self._think is not None:
            self._think.separate_reasoning_seen()

    def _feed_gated(self, pieces) -> list:
        events: list = []
        for inside, text in pieces:
            events += [("text", text)] if inside else self._feed_answer(text)
        return events

    def _feed_answer(self, text: str) -> list:
        if self.dormant:
            return [("text", text)] if text else []
        if self._native is not None:
            return self._feed_native(text)
        self._buffer += text
        return self._drain()

    def _feed_native(self, text: str) -> list:
        if self._relayed is None:
            return [("text", text)] if text else []
        self._buffer += text
        events: list = []
        if not self._holding:
            opener = self._native.open
            start = cut = self._buffer.find(opener)
            if start < 0:
                cut = self._buffer.find(opener[0], 1 - len(opener))
                while cut >= 0 and not opener.startswith(self._buffer[cut:]):
                    cut = self._buffer.find(opener[0], cut + 1)
                if cut < 0:
                    cut = len(self._buffer)
            if cut:
                events.append(("text", self._buffer[:cut]))
                self._relayed += self._buffer[:cut]
                self._buffer = self._buffer[cut:]
            self._holding = start >= 0
        if self._holding and len(self._buffer) > _MAX_HOLD_CHARS:
            events.append(("text", self._buffer))
            self._buffer, self._holding, self._relayed = "", False, None
        return events

    def _unpromoted(self, gap: str, markup: str) -> list:
        if not self._only_at_end:
            return [("text", gap + markup)]
        return [("text", gap), ("markup", markup)] if gap else [("markup", markup)]

    def _drain(self) -> list:
        events: list = []
        while True:
            if not self._holding:
                self._strict_gate.release()
                if "<" not in self._buffer and "[" not in self._buffer:
                    if self._buffer:
                        events.append(("text", self._buffer))
                        self._buffer = ""
                    return events
                start = _earliest_signal(self._buffer)
                if start >= 0:
                    if start:
                        events.append(("text", self._buffer[:start]))
                    self._buffer = self._buffer[start:]
                    self._holding = True
                else:
                    keep = _partial_signal_suffix(self._buffer)
                    emit = self._buffer[: len(self._buffer) - keep]
                    if emit:
                        events.append(("text", emit))
                    self._buffer = self._buffer[len(self._buffer) - keep :]
                    return events
            # A whole-buffer reparse per chunk is quadratic in the held size.
            may_parse = self._strict_gate.may_parse(self._buffer)
            parsed, spans = (
                parse_tool_calls_from_text(
                    self._buffer,
                    id_offset = self._id_offset,
                    allow_incomplete = False,
                    with_spans = True,
                    skip_unread = self._asks_again,
                )
                if may_parse
                else ([], [])
            )
            # A bracket call after a still-open tag block is that block's argument text.
            if (
                parsed
                and self._buffer.startswith("<")
                and not self._buffer.startswith("<", spans[0][0])
                and _closed_signal_span(self._buffer) is None
            ):
                parsed, spans = [], []
            # Qwen3.5's <function=...> closes inside an open <tool_call>; promoting it would relay the wrapper as text.
            if (
                parsed
                and len(self._buffer) <= _MAX_HOLD_CHARS
                and _inside_open_wrapper(self._buffer, spans[0][0])
            ):
                return events
            if not parsed:
                # Its close tags are gate tokens, so a closed gate means no closed span.
                closed_span = _closed_signal_span(self._buffer) if may_parse else None
                if closed_span:
                    _start, end = closed_span
                    events.append(("text", self._buffer[:end]))
                    self._buffer = self._buffer[end:]
                    self._holding = False
                    continue
                if len(self._buffer) > _MAX_HOLD_CHARS:
                    events.append(("text", self._buffer))
                    self._buffer = ""
                    self._holding = False
                    continue
                return events
            pos = 0
            run_end = spans[0][1]
            for order, (call, (start, end)) in enumerate(zip(parsed, spans)):
                # Stop at the first gap, so what follows is held again and not flushed early.
                if order and start != run_end:
                    break
                promoted = _promote(
                    [call],
                    self._allowed,
                    id_offset = self._id_offset,
                    tool_schemas = self._tool_schemas,
                )
                if promoted:
                    if self._buffer[pos:start]:
                        events.append(("text", self._buffer[pos:start]))
                    events.append(("tool_call", promoted[0]))
                    self._promoted_spans[promoted[0]["id"]] = self._buffer[start:end]
                    self._id_offset += 1
                else:
                    # Undeclared/unusable name: markup is DATA, flush it (and prior text) verbatim.
                    events += self._unpromoted(self._buffer[pos:start], self._buffer[start:end])
                pos = end
                run_end = end
            self._buffer = self._buffer[run_end:]
            self._holding = False

    def finalize(self, promote: bool = True) -> list:
        """Only promoted call markup is dropped; all other residue is flushed as text."""
        events = self._finalize(promote)
        return (
            self._end_hold(events) if promote else self._hold_calls(events) + self._release_calls()
        )

    def _end_hold(self, events: list) -> list:
        events = self._hold_calls(events)
        held, self._at_end = self._at_end, []
        return events + [("text" if kind == "markup" else kind, value) for kind, value in held]

    def _finalize(self, promote: bool) -> list:
        if self._think is not None:
            lead, self._think = self._feed_gated(self._think.flush()), None
            return lead + self._finalize(promote)
        self._strict_gate.release()
        if not self._buffer:
            return []
        residue, self._buffer = self._buffer, ""
        holding, self._holding = self._holding, False
        if self.dormant or not holding:
            return [("text", residue)]
        if self._native is not None:
            # Held whole, so its closed blocks promote even when cut-off calls may not.
            healed = _heal_native_text(
                self._relayed + residue,
                self._native,
                self._allowed,
                self._tool_schemas,
                allow_incomplete = promote,
                start = len(self._relayed),
            )
            if healed is None:
                return [("text", residue)]
            events, sources = healed
            self._promoted_spans.update(sources)
            self._id_offset += len(sources)
            return events
        if not promote:
            return [("text", residue)]
        parsed, spans = parse_tool_calls_from_text(
            residue,
            id_offset = self._id_offset,
            allow_incomplete = True,
            with_spans = True,
            skip_unread = self._asks_again,
        )
        events: list = []
        pos = 0
        any_promoted = False
        for call, (start, end) in zip(parsed, spans):
            promoted = _promote(
                [call],
                self._allowed,
                id_offset = self._id_offset,
                tool_schemas = self._tool_schemas,
            )
            if promoted:
                if residue[pos:start]:
                    events.append(("text", residue[pos:start]))
                events.append(("tool_call", promoted[0]))
                self._promoted_spans[promoted[0]["id"]] = residue[start:end]
                self._id_offset += 1
                any_promoted = True
            else:
                events += self._unpromoted(residue[pos:start], residue[start:end])
            pos = end
        if not any_promoted:
            return [("text", residue)]
        tail = residue[pos:].strip()
        if tail:
            events.append(("text", tail))
        return events


def _first_choice_message(data: Any) -> Optional[dict]:
    """Upstream error bodies can carry a null message or no choices, so the shape is never assumed."""
    try:
        message = data["choices"][0]["message"]
    except (KeyError, IndexError, TypeError):
        return None
    return message if isinstance(message, dict) else None


def _last_assistant_text(data: Any) -> str:
    message = _first_choice_message(data)
    content = message.get("content") if message else None
    return content if isinstance(content, str) else ""


def _heal_would_promote(
    text: str,
    allowed_tools: set,
    tools: Optional[list] = None,
    native: Optional[NativeToolFormat] = None,
) -> bool:
    if native is not None:
        return bool(
            heal_openai_message_events({"content": text}, allowed_tools, tools, native = native)
        )
    parsed = parse_tool_calls_from_text(text, allow_incomplete = True)
    tool_schemas = _tool_schemas_by_name(tools) if tools is not None else None
    return bool(_promote(parsed, allowed_tools, tool_schemas = tool_schemas))


def response_has_promotable_calls(
    data: Any,
    allowed_tools: set,
    tools: Optional[list] = None,
    *,
    native: Optional[NativeToolFormat] = None,
) -> bool:
    """Used to judge a nudge retry: an undeclared hallucinated call is not an improvement."""
    message = _first_choice_message(data)
    if not message:
        return False
    if data["choices"][0].get("finish_reason") == "length":
        return False
    tool_calls = message.get("tool_calls")
    if tool_calls:
        schemas = _tool_schemas_by_name(tools)
        for tc in tool_calls:
            fn = tc.get("function") if isinstance(tc, dict) else None
            name = fn.get("name") if isinstance(fn, dict) else None
            if not isinstance(name, str) or name not in allowed_tools:
                return False
            try:
                args = json.loads(fn.get("arguments"))
            except (TypeError, ValueError, RecursionError):
                return False
            if not isinstance(args, dict) or not _matches_schema(args, schemas.get(name)):
                return False
        return True
    text = message.get("content")
    if not isinstance(text, str):
        return False
    return _heal_would_promote(text, allowed_tools, tools, native)


_REPEAT_HINT = "The last two identical tool calls returned the same result. Use that result or try a different approach. Repeat only if new information is expected."


def discourage_tool_loop(messages, tools, auto_heal, response_format):
    if repeated_tool_result(messages) and heal_gate(
        auto_heal, tools, response_format = response_format
    ):
        return [*messages, {"role": "user", "content": _REPEAT_HINT}]
    return messages


def repeated_tool_result(messages):
    if len(messages) < 4:
        return False
    previous = None
    for assistant, result in (messages[-4:-2], messages[-2:]):
        if assistant.get("role") != "assistant" or result.get("role") != "tool":
            return False
        calls = assistant.get("tool_calls")
        if not isinstance(calls, list) or len(calls) != 1 or not isinstance(calls[0], dict):
            return False
        call = calls[0]
        if not call.get("id") or call["id"] != result.get("tool_call_id"):
            return False
        fn = call.get("function")
        output = result.get("content")
        if not isinstance(fn, dict) or not fn.get("name") or not isinstance(output, str):
            return False
        args = fn.get("arguments")
        try:
            if isinstance(args, str):
                args = json.loads(args)
            if not isinstance(args, dict):
                return False
            signature = (
                fn["name"],
                json.dumps(args, sort_keys = True),
                hashlib.sha256(output.encode("utf-8", "surrogatepass")).digest(),
            )
        except (ValueError, TypeError, RecursionError):
            return False
        if previous is not None and signature != previous:
            return False
        previous = signature
    return True


_ACTION = r"(?:run|execute|edit|fix|write|create|update|read|check|inspect|search|look up|test|build|install)"


def nudge_should_retry(
    data: Any,
    allowed_tools: Optional[set],
    tools: Optional[list] = None,
    *,
    messages = None,
    native: Optional[NativeToolFormat] = None,
) -> bool:
    if not allowed_tools:
        return False
    message = _first_choice_message(data)
    if not message or message.get("tool_calls"):
        return False
    text = message.get("content")
    if not isinstance(text, str) or data["choices"][0].get("finish_reason") not in (None, "stop"):
        return False
    if messages and (messages[-1].get("content") == _REPEAT_HINT or repeated_tool_result(messages)):
        return False
    if messages and messages[-1].get("role") == "user":
        request = messages[-1].get("content")
        if isinstance(request, str) and re.search(
            r"\b(?:plan|explain|describe|without|don['’]t|do not|only)\b", request, re.I
        ):
            return False
    if _has_heal_signal(text):
        return not _heal_would_promote(text, allowed_tools, tools, native)
    if not messages or messages[-1].get("role") != "user":
        return False
    request = messages[-1].get("content")
    return bool(
        isinstance(request, str)
        and re.match(rf"\s*(?:please\s+)?{_ACTION}\b", request, re.I)
        and re.fullmatch(
            rf"(?:I(?:['’]ll| will)|Let me)\s+{_ACTION}\b[^.!?\n]{{0,180}}\.?", text.strip(), re.I
        )
    )


def nudge_messages(data: Any, allowed_tools: set) -> list:
    """Appended to the original body so the prompt prefix stays byte-identical for llama-server's cache."""
    tool_hint = " or ".join(f"`{name}`" for name in sorted(allowed_tools)) or "an available tool"
    return [
        {"role": "assistant", "content": _last_assistant_text(data)},
        {
            "role": "user",
            "content": (
                "You have access to the declared tools. If a tool is needed to "
                f"complete the action you described, call {tool_hint} now using the "
                "native tool-call format with valid JSON arguments, not prose. If no "
                "tool is needed, provide the final answer directly."
            ),
        },
    ]


def _thought_end(text: str, closers: tuple[str, ...]) -> int:
    return min(
        (start + len(close) for close in closers if (start := text.find(close)) >= 0), default = 0
    )


def _leading_thought_closers(lead, pairs):
    return tuple(close for opener, close in pairs if lead.startswith(opener))


class LeadingThinkGate:
    """Without this, a call rehearsed in inlined reasoning would be promoted."""

    def __init__(self, prefilled_thought_closers: tuple[str, ...] = ()) -> None:
        self._state = "think" if prefilled_thought_closers else "start"
        self._held = ""
        self._closers = prefilled_thought_closers
        self._prefilled = bool(prefilled_thought_closers)

    def separate_reasoning_seen(self) -> None:
        if self._prefilled:
            self._state = "start"
            self._prefilled = False

    def feed(self, text: str) -> list:
        self._prefilled = False
        if self._state == "body":
            return [(False, text)]
        self._held += text
        if self._state == "start":
            lead = self._held.lstrip()
            if any(len(lead) < len(o) and o.startswith(lead) for o, _ in INLINE_THOUGHT_PAIRS):
                return []
            closers = _leading_thought_closers(lead, INLINE_THOUGHT_PAIRS)
            if not closers:
                held, self._held, self._state = self._held, "", "body"
                return [(False, held)]
            self._state, self._closers = "think", closers
        end = _thought_end(self._held, self._closers)
        if end == 0:
            keep = max(_partial_suffix_len(self._held, close) for close in self._closers)
            out, self._held = (
                self._held[: len(self._held) - keep],
                self._held[len(self._held) - keep :],
            )
            return [(True, out)] if out else []
        think, rest = self._held[:end], self._held[end:]
        self._held, self._state = "", "body"
        return [(True, think)] + ([(False, rest)] if rest else [])

    def flush(self) -> list:
        held, self._held = self._held, ""
        inside = self._state == "think"
        self._state = "body"
        return [(inside, held)] if held else []


def _partial_suffix_len(text: str, token: str) -> int:
    for size in range(min(len(token) - 1, len(text)), 0, -1):
        if text.endswith(token[:size]):
            return size
    return 0


class OpenAIChunkHealer:
    def __init__(
        self,
        allowed_tools: set,
        tools: Optional[list],
        *,
        native: Optional[NativeToolFormat] = None,
        parallel_tool_calls: Optional[bool] = None,
        chunk_id: str = "",
        model: str = "",
        created: int = 0,
        skip_leading_think: bool = False,
        prefilled_thought_closers: tuple[str, ...] = (),
    ) -> None:
        self.healer = StreamToolCallHealer(
            allowed_tools,
            tools,
            native = native,
            skip_leading_think = skip_leading_think,
            prefilled_thought_closers = prefilled_thought_closers,
        )
        self._single_call = parallel_tool_calls is False
        self.chunk_id = chunk_id
        self.model = model
        self.created = created
        self.call_index = 0

    @property
    def healed(self) -> bool:
        return self.healer.healed

    @property
    def dormant(self) -> bool:
        return self.healer.dormant and not self.call_index

    def note_chunk(self, chunk: dict) -> None:
        if isinstance(chunk.get("id"), str):
            self.chunk_id = chunk["id"]
        if isinstance(chunk.get("model"), str):
            self.model = chunk["model"]
        if isinstance(chunk.get("created"), int):
            self.created = chunk["created"]

    def event_lines(self, events) -> list:
        lines = []
        for kind, value in events:
            if kind == "text":
                if not value:
                    continue
                delta = {"content": value}
            else:
                if self._single_call and self.call_index >= 1:
                    continue
                delta = {
                    "tool_calls": [
                        {
                            "index": self.call_index,
                            "id": client_tool_call_id(value["id"]),
                            "type": "function",
                            "function": value["function"],
                        }
                    ]
                }
                self.call_index += 1
            chunk = {
                "id": self.chunk_id,
                "object": "chat.completion.chunk",
                "created": self.created,
                "model": self.model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
            }
            lines.append("data: " + json.dumps(chunk, ensure_ascii = False))
        return lines

    def finalize_lines(self, promote: bool = True) -> list:
        return self.event_lines(self.healer.finalize(promote = promote))

    def transform(self, chunk: dict, raw_line: str) -> list:
        choices = chunk.get("choices")
        if not (isinstance(choices, list) and choices and isinstance(choices[0], dict)):
            return [raw_line]
        choice = choices[0]
        delta = choice.get("delta")
        delta = delta if isinstance(delta, dict) else {}
        if has_separate_reasoning(delta):
            self.healer.separate_reasoning_seen()
        if delta.get("tool_calls"):
            lines = self.event_lines(self.healer.structured_tool_call_seen())
            if self.call_index:
                if self._single_call:
                    # A healed call used the single slot; drop the native call or the client gets two.
                    del delta["tool_calls"]
                    if delta or choice.get("finish_reason") or chunk.get("usage"):
                        lines.append("data: " + json.dumps(chunk, ensure_ascii = False))
                    return lines
                # Clients merge tool-call deltas by index, so shift native calls past the healed ones.
                for tc in delta["tool_calls"]:
                    if isinstance(tc, dict) and isinstance(tc.get("index"), int):
                        tc["index"] += self.call_index
                return lines + ["data: " + json.dumps(chunk, ensure_ascii = False)]
            return lines + [raw_line]
        content = delta.get("content")
        finish = choice.get("finish_reason")
        if not isinstance(content, str) or not content:
            if not finish:
                return [raw_line]
            lines = self.finalize_lines(promote = finish != "length")
            if self.healed and finish == "stop":
                choice["finish_reason"] = "tool_calls"
                return lines + ["data: " + json.dumps(chunk, ensure_ascii = False)]
            return lines + [raw_line]
        events = self.healer.feed(content)
        if finish:
            events += self.healer.finalize(promote = finish != "length")
        if not finish and events == [("text", content)]:
            return [raw_line]
        del delta["content"]
        prefix_lines = []
        if delta:
            prefix_chunk = {k: v for k, v in chunk.items() if k != "usage"}
            prefix_choice = dict(choice)
            prefix_choice["delta"] = dict(delta)
            prefix_choice["finish_reason"] = None
            prefix_chunk["choices"] = [prefix_choice]
            prefix_lines.append("data: " + json.dumps(prefix_chunk, ensure_ascii = False))
            delta.clear()
        lines = prefix_lines + self.event_lines(events)
        if delta or finish or chunk.get("usage"):
            if self.healed and finish == "stop":
                choice["finish_reason"] = "tool_calls"
            lines.append("data: " + json.dumps(chunk, ensure_ascii = False))
        return lines


class OpenAISSEHealer:
    def __init__(self, chunks: OpenAIChunkHealer) -> None:
        self.chunks = chunks
        self._finished = False

    def feed(self, line: str) -> list:
        if not isinstance(line, str) or not line.startswith("data:"):
            return [line]
        data = line[5:].strip()
        if data == "[DONE]":
            return self.flush() + [line]
        try:
            chunk = json.loads(data)
        except ValueError:
            return [line]
        if not isinstance(chunk, dict) or "error" in chunk:
            return [line]
        self.chunks.note_chunk(chunk)
        choices = chunk.get("choices")
        first = choices[0] if isinstance(choices, list) and choices else None
        if isinstance(first, dict) and first.get("finish_reason"):
            self._finished = True
        if self.chunks.dormant:
            return [line]
        return self.chunks.transform(chunk, line)

    def flush(self) -> list:
        if self._finished:
            return []
        self._finished = True
        return self.chunks.finalize_lines()
