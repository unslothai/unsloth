# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Promotes text tool calls for declared tools only; unmatched output is never deleted. Opt out:
auto_heal_tool_calls false or UNSLOTH_DISABLE_TOOL_CALL_HEALING=1; UNSLOTH_DISABLE_SINGLE_PARAM_HEAL=1
turns off only the garbled-opener repair for single string parameter tools."""

import bisect
import hashlib
import heapq
import itertools
import json
import os
import re
import uuid
from collections.abc import Mapping
from functools import lru_cache, partial
from typing import Any, Callable, NamedTuple, Optional

from core.inference.chat_template_helpers import (
    INLINE_THOUGHT_PAIRS,
    NATIVE_THOUGHT_PAIRS,
    _template_strings,
)
from core.inference.tool_call_parser import (
    _ATTR_FUNC_OPEN_RE,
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
    coerce_arguments_by_schema,
    coerce_tool_arguments,
)
from core.tool_healing import (
    _MISTRAL_ARRAY_RE,
    _MISTRAL_BRACKET_RE,
    _THINK_OPEN_RE,
    _THINK_TAG_RE,
    parse_tool_calls_from_text as _parse_text,
)

parse_tool_calls_from_text = partial(_parse_text, client_calls = True)

# Only formats this parser can promote, narrower than TOOL_XML_SIGNALS: a loop-only marker would buffer a streamed call as prose unpromoted.
_HEAL_SIGNALS = (
    "<tool_call>",
    "<|tool_call>",
    "<function=",
    "[TOOL_CALLS]",
    # TML Inkling native call marker (leaks as text when the server-side parser misses a narration-then-call turn).
    "<|content_invoke_tool_json|>",
)


def _has_heal_signal(text: str) -> bool:
    return any(s in text for s in _HEAL_SIGNALS)


# Read once at import (same convention as the other UNSLOTH_* switches).
_HEALING_DISABLED = os.environ.get("UNSLOTH_DISABLE_TOOL_CALL_HEALING", "0") == "1"
_SINGLE_PARAM_HEAL_DISABLED = os.environ.get("UNSLOTH_DISABLE_SINGLE_PARAM_HEAL", "0") == "1"
# Nudging is opt-in: per-request nudge_tool_calls=true or UNSLOTH_TOOL_CALL_NUDGE=1 by default.
_NUDGE_DEFAULT = os.environ.get("UNSLOTH_TOOL_CALL_NUDGE", "0") == "1"


def response_format_constrains_decoding(response_format: Any) -> bool:
    return response_format is not None and response_format != {"type": "text"}


def nudge_enabled(request_flag: Optional[bool], *, response_format: Any = None) -> bool:
    if response_format_constrains_decoding(response_format):
        return False
    return _NUDGE_DEFAULT if request_flag is None else bool(request_flag)


_MAX_SIGNAL_LEN = max(len(s) for s in _HEAL_SIGNALS)
# Hold limit: a suspected tool block longer than this is declared a false alarm and flushed as text, bounding memory on a rambling model.
_MAX_HOLD_CHARS = 64 * 1024
# Each closer a native block fails to parse at costs a reparse of the whole block.
_MAX_NATIVE_CLOSERS = 16


class HealTools(set):
    single_string_param = False
    single_keys: dict = {}


@lru_cache(maxsize = 64)
def _template_writes_xml_parameters(template: str) -> bool:
    return "<function=" in template and "<parameter=" in template and "</parameter>" in template


def single_param_heal_enabled(*templates: Any) -> bool:
    if _SINGLE_PARAM_HEAL_DISABLED:
        return False
    return any(
        _template_writes_xml_parameters(body)
        for template in templates
        for body in _template_strings(template)
    )


def backend_chat_templates(backend: Any) -> tuple:
    return (
        getattr(backend, "chat_template", None),
        getattr(backend, "chat_template_override", None),
    )


def heal_gate(
    auto_heal: Optional[bool],
    tools: Optional[list],
    tool_choice: Any = None,
    *,
    response_format: Any = None,
    chat_template: Any = None,
) -> Optional[set]:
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
    if names and chat_template is not None and single_param_heal_enabled(chat_template):
        names = HealTools(names)
        names.single_string_param = True
        schemas = _tool_schemas_by_name(tools)
        names.single_keys = {
            name: key
            for name in names
            if (key := _single_string_param_key(name, schemas.get(name), schemas)) is not None
        }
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
    """Promoted args are typed to the schema; XML arrives as raw strings and truncation is healed here."""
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
    """A model's own tool-call block format. llama-server parses these itself, but an in-process
    model's output reaches the client healer raw; as there, only the template's format is healed."""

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
    """Opening of the model's own call markup for a forced tool_choice (in-process engines have no
    grammar to force one); empty unless every template body with a call format agrees on it."""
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
    """The block format the model's chat template writes tool calls in, if it is one of these."""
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
    """Events for ``text[start:]`` with every block promoted, and each call's source; None keeps the
    text. All or nothing: other-format markup outside the blocks could quote a block that would run."""
    blocks: list = []
    # Markup quoted in a leading JSON answer is data, as on the generic path.
    lead = len(text) - len(text.lstrip())
    try:
        lead = (
            json.JSONDecoder().raw_decode(text, lead)[1] if text.startswith(("{", "["), lead) else 0
        )
    except (ValueError, RecursionError):
        lead = 0
    pos = lead
    while (begin := text.find(fmt.open, pos)) >= 0:
        think = _THINK_OPEN_RE.search(text, pos, begin)
        if think is not None:
            pos = _THINK_TAG_RE.match(text, think.start()).end()
            continue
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


def _single_param_wanted(allowed_tools: Any) -> bool:
    return bool(getattr(allowed_tools, "single_keys", None)) and not _SINGLE_PARAM_HEAL_DISABLED


_WRAP_OPEN = "<tool_call>"
_WRAP_CLOSE_TAG = "</tool_call>"
_XML_FUNC_CLOSE = "</function>"
_XML_PARAM_CLOSE = "</parameter>"
_SP_HEAD_RE = re.compile(
    r"(<tool_call>\s*)?(?:"
    r"<function=([\w-]+)(?:[=:]([\w-]+)>|(>)|[=:]?(?=[^\S\n]*\n))"
    r"|<(?:function|=)?([\w-]+)>"
    r"|<parameter=([\w-]+)>(?=[^\S\n]*\n[^\S\n]*<parameter=)"
    r")[^\S\n]*\n?"
)
_SP_OPENER_RE = re.compile(
    r"[^\S\n]*(?:"
    r"<(?:parameter|function)[=>]?([\w-]+)>"
    r"|<=?([\w-]+)>"
    r"|=?([\w-]+)>"
    r"|([\w-]+):?"
    r")[^\S\n]*\n"
)
_SP_PARAM_RE = re.compile(r"[^\S\n]*<parameter=([\w-]+)>[^\S\n]*\n?")
_SP_BLANK_LINES_RE = re.compile(r"(?:[^\S\n]*\n)*")
_SP_OPENER_WORDS = ("function", "parameter", "tool_call")
_SP_WRAP_CLOSE_RE = re.compile(r"\s*</tool_call>")
_SP_VALUE_MARKUP = tuple(
    sorted(
        {
            *_FOREIGN_SIGNALS,
            _WRAP_CLOSE_TAG,
            "<function",
            "</function",
            "<parameter",
            "</parameter",
            "<think>",
            "</think>",
            "[THINK]",
            "[/THINK]",
            "<tool_response>",
            "</tool_response>",
            "<|im_start|>",
            "<|im_end|>",
        }
    )
)


def _single_string_param_key(name: Any, schema: Any, tool_schemas: dict) -> Optional[str]:
    """The tool's one required string parameter, or None if its call tags could misread it."""
    key = _string_arg_key_from_schema(schema)
    if key is None:
        return None
    properties = schema["properties"]
    prop = properties[key]
    if not isinstance(prop, dict) or "enum" in prop or "const" in prop:
        return None
    prop_type = prop.get("type")
    if prop_type != "string" and not (isinstance(prop_type, list) and "string" in prop_type):
        return None
    # <function=KEY> must not name another tool, nor <parameter=NAME> another parameter.
    if key != name and (key in tool_schemas or name in properties):
        return None
    return key


def _lacks_single_string_value(arguments: Any, name: str, key: str) -> bool:
    if not isinstance(arguments, str):
        return False
    at = arguments.find(f'"{key}": "')
    if at >= 0 and not arguments.startswith('"', at + len(key) + 5):
        # The tool's name as an empty leading parameter is the duplicated-opener shape.
        return name != key and arguments.startswith(f'{{"{name}": ""')
    try:
        loaded = json.loads(arguments)
    except ValueError:
        return False
    if not isinstance(loaded, dict):
        return False
    value = loaded.get(key)
    return value is None or (isinstance(value, str) and not value.strip())


def _opens_with_residue(value: str, key: str, name: str) -> bool:
    text = value.lstrip()
    if text[:1] in "<>=" or (text[:1] == "/" and text.startswith((key, name), 1)):
        return True
    newline = text.find("\n")
    line = (text if newline < 0 else text[:newline]).strip()
    lead = line.lstrip("{\"' ")
    for token in (key, name):
        if lead.startswith(token) and lead[len(token) :].lstrip("\"' ")[:1] in ("=", ":"):
            return True
    if any(ch.isspace() for ch in line):
        return False
    word = line.rstrip(":>")
    return line.endswith(">") or any(word in piece for piece in (*_SP_OPENER_WORDS, key, name))


def _find_all(text: str, token: str) -> list:
    found = []
    at = text.find(token)
    while at >= 0:
        found.append(at)
        at = text.find(token, at + len(token))
    return found


class _SingleParamBlock(NamedTuple):
    start: int
    end: int
    inner_start: int
    inner_end: int
    name: str
    key: str
    canonical: str
    canonical_inner: int


def _single_param_block(
    content: str, pos: int, limit: int, func_close: Callable[[int], int], keys: dict
) -> tuple:
    """``(block or None, floor)``: a refused header still owns the text up to its </function>, so nothing in between is a call."""
    head = _SP_HEAD_RE.match(content, pos)
    if head is None:
        return None, pos
    wrapper, plain_name, glued, plain_close, bare_name, param_name = head.groups()
    name = plain_name or bare_name or param_name
    key = keys.get(name)
    if key is None or (glued is not None and glued not in (key, name)):
        return None, pos
    garbled_head = plain_close is None
    if garbled_head and wrapper is None:
        return None, pos
    body_start = head.end()
    close = func_close(body_start)
    if close < 0:
        return None, pos
    end = close + len(_XML_FUNC_CLOSE)
    if close > limit:
        return None, end
    param_close = content.rfind(_XML_PARAM_CLOSE, body_start, close)
    if (
        param_close < 0
        or content.find(_XML_PARAM_CLOSE, body_start, param_close) >= 0
        or content[param_close + len(_XML_PARAM_CLOSE) : close].strip()
    ):
        return None, end
    value_start = None
    standard_opener = False
    lead = _SP_BLANK_LINES_RE.match(content, body_start, param_close).end()
    opener = _SP_OPENER_RE.match(content, lead, param_close)
    if opener is not None:
        tagged, short, cut, bare = opener.groups()
        if (tagged or short or cut or bare) in (key, name):
            value_start = opener.end()
            standard_opener = opener.group().strip() == f"<parameter={key}>"
            if not standard_opener:
                second = _SP_PARAM_RE.match(content, value_start, param_close)
                if second is not None and second.group(1) == key:
                    value_start = second.end()
    if value_start is None:
        standard = _SP_PARAM_RE.match(content, lead, param_close)
        if standard is not None and standard.group(1) == key:
            value_start = standard.end()
            standard_opener = True
        else:
            value_start = body_start
    if standard_opener and not garbled_head and glued is None:
        return None, end
    value = content[value_start:param_close]
    if (
        not value.strip()
        or any(marker in value for marker in _SP_VALUE_MARKUP)
        or _opens_with_residue(value, key, name)
    ):
        return None, end
    inner_end = end
    if wrapper is not None:
        wrap_close = _SP_WRAP_CLOSE_RE.match(content, inner_end)
        if wrap_close is not None:
            end = wrap_close.end()
    canonical = (
        f"{wrapper or ''}<function={name}>\n<parameter={key}>\n{value}{content[param_close:end]}"
    )
    block = _SingleParamBlock(
        pos, end, pos + len(wrapper or ""), inner_end, name, key, canonical, len(wrapper or "")
    )
    return block, end


def _repair_single_string_params(
    content: str,
    parsed: list,
    spans: list,
    allowed_tools: set,
    tool_schemas: Optional[dict],
    parses: tuple = (True,),
) -> Optional[tuple]:
    """Returns ``(parsed, spans, repaired spans)`` or None. A block is taken only if its rewrite parses as one call in every ``parses`` mode."""
    keys = getattr(allowed_tools, "single_keys", None)
    if (
        not keys
        or not tool_schemas
        or _XML_FUNC_CLOSE not in content
        or _XML_PARAM_CLOSE not in content
    ):
        return None
    lacking = None
    wrapped = 0
    for index, (call, span) in enumerate(zip(parsed, spans)):
        start = span[0]
        if not content.startswith(_WRAP_OPEN, start):
            while start > 0 and content[start - 1].isspace():
                start -= 1
            start -= len(_WRAP_OPEN)
        if start >= 0 and content.startswith(_WRAP_OPEN, start):
            wrapped += 1
        function = call["function"]
        name = function.get("name")
        key = keys.get(name)
        if key is not None and _lacks_single_string_value(function.get("arguments"), name, key):
            if lacking is None:
                lacking = set()
            lacking.add(index)
    if lacking is None and content.count(_WRAP_OPEN) <= wrapped:
        return None

    wraps = _find_all(content, _WRAP_OPEN)
    closes = _find_all(content, _XML_FUNC_CLOSE)
    headers = _find_all(content, "<function")
    wrap_closes = _find_all(content, _WRAP_CLOSE_TAG)
    ends = sorted(closes + wrap_closes) if wrap_closes else closes
    starts = [span[0] for span in spans]
    sorted_spans = all(a <= b for a, b in zip(starts, starts[1:]))

    def owner(pos: int) -> Optional[int]:
        if sorted_spans:
            index = bisect.bisect_right(starts, pos) - 1
            return index if index >= 0 and pos < spans[index][1] else None
        return next((i for i, (s, e) in enumerate(spans) if s <= pos < e), None)

    candidates = {spans[index][0] for index in lacking or ()}
    for at in wraps:
        index = owner(at)
        if index is None or (lacking is not None and index in lacking):
            candidates.add(at)

    def func_close(begin: int) -> int:
        index = bisect.bisect_left(closes, begin)
        return closes[index] if index < len(closes) else -1

    blocks = []
    floor = 0
    for pos in sorted(candidates):
        if pos < floor:
            continue
        before = bisect.bisect_left(ends, pos)
        earlier = bisect.bisect_right(headers, ends[before - 1] if before else -1)
        if earlier < len(headers) and headers[earlier] < pos:
            continue
        nxt = bisect.bisect_right(wraps, pos)
        limit = wraps[nxt] if nxt < len(wraps) else len(content)
        if nxt and wraps[nxt - 1] != pos:
            closed = bisect.bisect_left(wrap_closes, wraps[nxt - 1])
            if closed == len(wrap_closes) or wrap_closes[closed] > pos:
                continue
        block, floor = _single_param_block(content, pos, limit, func_close, keys)
        if block is not None:
            blocks.append(block)
    if not blocks:
        return None

    pieces = []
    expected = []
    cursor = 0
    length = 0
    for block in blocks:
        pieces.append(content[cursor : block.start])
        length += block.start - cursor
        outer = (length, length + len(block.canonical))
        inner = (
            length + block.canonical_inner,
            outer[1] - (block.end - block.inner_end),
        )
        expected.append((outer, inner))
        pieces.append(block.canonical)
        length = outer[1]
        cursor = block.end
    pieces.append(content[cursor:])
    rewritten = "".join(pieces)

    confirmed: Optional[list] = None
    for allow_incomplete in parses:
        calls, call_spans = parse_tool_calls_from_text(
            rewritten, allow_incomplete = allow_incomplete, with_spans = True
        )
        by_span = dict(zip(call_spans, calls))
        call_starts = sorted(s for s, _e in call_spans)
        seen = []
        for block, (outer, inner) in zip(blocks, expected):
            hit = None
            for kind, span in (("outer", outer), ("inner", inner)):
                call = by_span.get(span)
                if call is None or call["function"].get("name") != block.name:
                    continue
                arguments = _loaded_arguments(call)
                if (
                    isinstance(arguments, dict)
                    and list(arguments) == [block.key]
                    and isinstance(arguments[block.key], str)
                    and arguments[block.key].strip()
                    and bisect.bisect_left(call_starts, outer[1])
                    - bisect.bisect_left(call_starts, outer[0])
                    == 1
                ):
                    hit = (kind, call)
                    break
            seen.append(hit)
        if confirmed is None:
            confirmed = seen
        else:
            confirmed = [a if a and b and a[0] == b[0] else None for a, b in zip(confirmed, seen)]
    if not confirmed or not any(confirmed):
        return None

    drop = set()
    added = []
    reach = list(itertools.accumulate((e for _s, e in spans), max)) if sorted_spans else None
    for block, hit in zip(blocks, confirmed):
        if hit is None:
            continue
        kind, call = hit
        span = (block.start, block.end) if kind == "outer" else (block.inner_start, block.inner_end)
        window = (
            range(bisect.bisect_right(reach, block.start), bisect.bisect_left(starts, block.end))
            if reach is not None
            else range(len(spans))
        )
        inside = [
            index
            for index in window
            if spans[index][0] < block.end and spans[index][1] > block.start
        ]
        # Only debris may be dropped: a valueless call, an undeclared opener, or this call read from a doubled header.
        arguments = _loaded_arguments(call)
        if any(
            spans[index][0] < block.start
            or spans[index][1] > block.end
            or not (
                (lacking is not None and index in lacking)
                or parsed[index]["function"].get("name") not in tool_schemas
                or (
                    parsed[index]["function"].get("name") == block.name
                    and _loaded_arguments(parsed[index]) == arguments
                )
            )
            for index in inside
        ):
            continue
        drop.update(inside)
        added.append((span, call))
    if not added:
        return None
    merged = [
        (span, call) for index, (call, span) in enumerate(zip(parsed, spans)) if index not in drop
    ]
    merged.extend(added)
    merged.sort(key = lambda item: item[0][0])
    return (
        [call for _span, call in merged],
        [span for span, _call in merged],
        {span for span, _call in added},
    )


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
    if _single_param_wanted(allowed_tools):
        repaired = _repair_single_string_params(
            content,
            parsed,
            spans,
            allowed_tools,
            tool_schemas,
            (True,) if allow_incomplete else (True, False),
        )
        if repaired is not None:
            parsed, spans, repaired_spans = repaired
            if closed is not None:
                closed |= repaired_spans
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


# A strict parse needs a JSON/Gemma close tag or </function>; else only a balanced Mistral/rehearsal bracket call parses.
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
    """``_balanced_json_span`` resumed from ``state`` (i, depth, in_string, escape) over appended text."""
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
    """``_balanced_bracket_end`` resumed from ``state`` (i, depth, in_string); a string escape at EOF waits."""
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


_MISTRAL_HEAD_RE = re.compile(_MISTRAL_BRACKET_RE.pattern.removesuffix(r"(?=\{)"))
_MISTRAL_PROBE = len("[CALL_ID]")


def _mistral_tag_ends(buffer: str, pos: int) -> tuple:
    """``(bracket end, array end, final)`` for the tag at ``pos``; ``final`` once appending cannot change them."""
    lead = _WS_RE.match(buffer, pos + len(_CALLS_TAG)).end()
    head = _MISTRAL_HEAD_RE.match(buffer, pos)
    reach = lead if head is None else max(lead, head.end() + _MISTRAL_PROBE)
    bracket = _MISTRAL_BRACKET_RE.match(buffer, pos) if head is not None else None
    array = _MISTRAL_ARRAY_RE.match(buffer, pos)
    return (
        None if bracket is None else bracket.end(),
        None if array is None else array.end(),
        reach < len(buffer),
    )


class _StrictParseGate:
    """False only when a strict parse of the held buffer is provably empty; scans resume over appended text."""

    __slots__ = (
        "_buf",
        "_closer",
        "_calls",
        "_args",
        "_scans",
        "_brace_close",
        "_any_close",
        "_calls_final",
        "_args_final",
        "_pending",
        "_opens",
    )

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
        self._calls_final = 0
        self._args_final = 0
        self._pending = ([], [])
        self._opens: list = []

    def release(self) -> None:
        """Drop the scan once the healer lets go of its held text."""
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
        calls, args = self._calls, self._args
        by_brace, by_any = self._pending
        while self._calls_final < len(calls):
            bracket_end, array_end, final = _mistral_tag_ends(buffer, calls[self._calls_final])
            if not final:
                break
            if bracket_end is not None:
                heapq.heappush(by_brace, bracket_end)
            if array_end is not None:
                heapq.heappush(by_any, array_end)
            self._calls_final += 1
        while self._args_final < len(args):
            brace = _WS_RE.match(buffer, args[self._args_final] + len(_ARGS_TAG)).end()
            if brace >= len(buffer):
                break
            if buffer.startswith("{", brace):
                heapq.heappush(by_brace, brace)
            self._args_final += 1
        opens = self._opens
        for waiting, close, is_array in ((by_brace, brace_close, False), (by_any, any_close, True)):
            while waiting and waiting[0] < close:
                opens.append((heapq.heappop(waiting), is_array))
        tail = []
        for pos in calls[self._calls_final : bisect.bisect_right(calls, any_close)]:
            bracket_end, array_end, _final = _mistral_tag_ends(buffer, pos)
            if bracket_end is not None and bracket_end < brace_close:
                tail.append((bracket_end, False))
            if array_end is not None and array_end < any_close:
                tail.append((array_end, True))
        for pos in args[self._args_final : bisect.bisect_right(args, brace_close)]:
            brace = _WS_RE.match(buffer, pos + len(_ARGS_TAG)).end()
            if brace < brace_close and buffer.startswith("{", brace):
                tail.append((brace, False))
        scans = self._scans
        for key in itertools.chain(opens, tail):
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


# A held wait can end only at one of these characters; other deltas leave the strict parse unchanged.
_WAKE_RE = re.compile(r"[>\]}`~]")


def _partial_signal_suffix(
    buffer: str,
    signals: tuple = _HEAL_SIGNALS,
    longest: int = _MAX_SIGNAL_LEN,
) -> int:
    """Length of the longest buffer suffix that is a proper prefix of a signal."""
    for length in range(min(len(buffer), longest - 1), 0, -1):
        tail = buffer[-length:]
        if any(signal.startswith(tail) for signal in signals):
            return length
    return 0


class StreamToolCallHealer:
    """Buffer-and-repair state machine for streamed passthrough content.

    ``feed(text)`` / ``finalize()`` yield ``("text", str)`` events for content
    to relay and ``("tool_call", dict)`` events carrying an OpenAI-shaped call
    (string ``function.arguments``). Normal prose is forwarded immediately; only
    a trailing partial-signal window (< max signal length) or a suspected tool
    block is ever withheld, so streaming latency stays bounded. A false alarm
    (the buffer can no longer become a parseable declared call) flushes the held
    text verbatim.
    """

    def __init__(
        self,
        allowed_tools: set,
        tools: Optional[list] = None,
        native: Optional[NativeToolFormat] = None,
        skip_leading_think: bool = False,
        prefilled_thought_closers: tuple[str, ...] = (),
    ) -> None:
        self._allowed = set(allowed_tools)
        # Kept from the argument: the set copy above drops the single-parameter keys.
        self._single_param_tools = allowed_tools if _single_param_wanted(allowed_tools) else None
        self._think = LeadingThinkGate(prefilled_thought_closers) if skip_leading_think else None
        # With a native format, text from its first opener is held to the end and healed whole.
        self._native = native
        self._relayed: Optional[list] = []
        self._pending: list = []
        self._pending_len = 0
        self._waiting = False

        self._tool_schemas = _tool_schemas_by_name(tools) if tools is not None else None
        self._buffer = ""
        self._holding = False
        self._id_offset = 0
        # Promotion is destructive; keep spans so a discarded call can return the model's words.
        self._promoted_spans: dict[str, str] = {}
        self._strict_gate = _StrictParseGate()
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
        held, self._buffer, self._holding = lead + self._held_text(), "", False
        return [("text", held)] if held else []

    def _held_text(self) -> str:
        self._waiting = False
        if self._pending:
            self._buffer += "".join(self._pending)
            self._pending.clear()
            self._pending_len = 0
        return self._buffer

    def _defer(self, text: str) -> bool:
        """Holds ``text`` back unexamined if the held buffer stays under the hold limit."""
        if len(self._buffer) + self._pending_len + len(text) > _MAX_HOLD_CHARS:
            return False
        self._pending.append(text)
        self._pending_len += len(text)
        return True

    def feed(self, text: str) -> list:
        if self._think is None:
            return self._feed_answer(text)
        return self._feed_gated(self._think.feed(text))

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
        if self._waiting and _WAKE_RE.search(text) is None and self._defer(text):
            return []
        self._buffer = self._held_text() + text
        return self._drain()

    def _feed_native(self, text: str) -> list:
        if self._relayed is None:
            return [("text", text)] if text else []
        if self._holding and self._defer(text):
            return []
        self._buffer = self._held_text() + text
        events: list = []
        if not self._holding:
            start = self._buffer.find(self._native.open)
            cut = (
                start
                if start >= 0
                else len(self._buffer)
                - _partial_signal_suffix(self._buffer, (self._native.open,), len(self._native.open))
            )
            if cut:
                events.append(("text", self._buffer[:cut]))
                self._relayed.append(self._buffer[:cut])
                self._buffer = self._buffer[cut:]
            self._holding = start >= 0
        if self._holding and len(self._buffer) > _MAX_HOLD_CHARS:
            events.append(("text", self._buffer))
            self._buffer, self._holding, self._relayed = "", False, None
        return events

    def _drain(self) -> list:
        events: list = []
        while True:
            if not self._holding:
                self._strict_gate.release()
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
                )
                if may_parse
                else ([], [])
            )
            if may_parse and self._single_param_tools is not None:
                repaired = _repair_single_string_params(
                    self._buffer,
                    parsed,
                    spans,
                    self._single_param_tools,
                    self._tool_schemas,
                    (False,),
                )
                if repaired is not None:
                    parsed, spans = repaired[:2]
            # A bracket call after a still-open tag block is that block's argument text.
            if (
                parsed
                and self._buffer.startswith("<")
                and not self._buffer.startswith("<", spans[0][0])
                and _closed_signal_span(self._buffer) is None
            ):
                parsed, spans = [], []
            # Qwen3.5's <function=...> closes inside a still-open <tool_call>; promoting it now would relay the wrapper as text.
            if (
                parsed
                and len(self._buffer) <= _MAX_HOLD_CHARS
                and _inside_open_wrapper(self._buffer, spans[0][0])
            ):
                self._waiting = True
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
                self._waiting = True
                return events
            pos = 0
            run_end = spans[0][1]
            for order, (call, (start, end)) in enumerate(zip(parsed, spans)):
                # Stop at the first gap or incomplete trailing block, so it re-holds and does not flush text early.
                if order and start != run_end:
                    break
                promoted = _promote(
                    [call],
                    self._allowed,
                    id_offset = self._id_offset,
                    tool_schemas = self._tool_schemas,
                )
                if promoted:
                    # Flush any leading text, then drop the promoted markup span.
                    if self._buffer[pos:start]:
                        events.append(("text", self._buffer[pos:start]))
                    events.append(("tool_call", promoted[0]))
                    self._promoted_spans[promoted[0]["id"]] = self._buffer[start:end]
                    self._id_offset += 1
                else:
                    # Undeclared/unusable name: markup is DATA, flush it (and prior text) verbatim.
                    events.append(("text", self._buffer[pos:end]))
                pos = end
                run_end = end
            # Everything past the drained run (later blocks) stays and is rescanned.
            self._buffer = self._buffer[run_end:]
            self._holding = False

    def finalize(self, promote: bool = True) -> list:
        """Keeps event order; only promoted call markup is dropped and all other residue flushes as text."""
        if self._think is not None:
            lead, self._think = self._feed_gated(self._think.flush()), None
            return lead + self.finalize(promote)
        self._strict_gate.release()
        if not self._held_text():
            return []
        residue, self._buffer = self._buffer, ""
        holding, self._holding = self._holding, False
        if self.dormant or not holding:
            return [("text", residue)]
        if self._native is not None:
            # Held whole, so its closed blocks promote even when cut-off calls may not.
            relayed = "".join(self._relayed)
            healed = _heal_native_text(
                relayed + residue,
                self._native,
                self._allowed,
                self._tool_schemas,
                allow_incomplete = promote,
                start = len(relayed),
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
        )
        if self._single_param_tools is not None:
            repaired = _repair_single_string_params(
                residue, parsed, spans, self._single_param_tools, self._tool_schemas
            )
            if repaired is not None:
                parsed, spans = repaired[:2]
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
                events.append(("text", residue[pos:end]))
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
    """First-choice assistant content of a non-streaming chat response, or ''."""
    message = _first_choice_message(data)
    content = message.get("content") if message else None
    return content if isinstance(content, str) else ""


def _heal_would_promote(
    text: str,
    allowed_tools: set,
    tools: Optional[list] = None,
) -> bool:
    """Whether ``heal_openai_message`` would promote at least one call."""
    tool_schemas = _tool_schemas_by_name(tools) if tools is not None else None
    if _single_param_wanted(allowed_tools):
        parsed, spans = parse_tool_calls_from_text(text, allow_incomplete = True, with_spans = True)
        repaired = _repair_single_string_params(text, parsed, spans, allowed_tools, tool_schemas)
        if repaired is not None:
            parsed = repaired[0]
    else:
        parsed = parse_tool_calls_from_text(text, allow_incomplete = True)
    return bool(_promote(parsed, allowed_tools, tool_schemas = tool_schemas))


def response_has_promotable_calls(
    data: Any,
    allowed_tools: set,
    tools: Optional[list] = None,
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
    return _heal_would_promote(text, allowed_tools, tools)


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
        return not _heal_would_promote(text, allowed_tools, tools)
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
