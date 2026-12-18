# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Grammar-constrained decoding for the MLX paths, through llguidance token bitmasks."""

import hashlib
import json
import re
import threading
import urllib.parse
from collections import OrderedDict
from dataclasses import dataclass
from typing import Optional

try:
    import llguidance as _llg
    import llguidance.hf as _llg_hf
    import llguidance.mlx as _llg_mlx

    LLGUIDANCE_AVAILABLE = True
    LLGUIDANCE_VERSION = str(_llg.get_version())
except Exception:
    _llg = None
    _llg_hf = None
    _llg_mlx = None
    LLGUIDANCE_AVAILABLE = False
    LLGUIDANCE_VERSION = None

SUPPORTED_RESPONSE_FORMAT_TYPES = ("text", "json_object", "json_schema")
# The route's form of a top-level GBNF ``grammar``; no client sends it as a response_format.
GRAMMAR_FORMAT_TYPE = "grammar"

MISSING_ENGINE_MESSAGE = (
    "response_format needs a grammar engine, and llguidance did not load. Install or repair "
    "it with `pip install llguidance==1.8.0`, or load a GGUF model to use llama.cpp's."
)

_PRELUDE_MAX_TOKENS = 4000

_THINK_MARKERS = ("<think>", "</think>")


class ResponseFormatError(ValueError):
    """Invalid or unhonorable ``response_format``; the message is client-safe."""

    public = True
    openai_param = "response_format"


class GrammarDesyncError(RuntimeError):
    """A token the mask never offered was committed; no change to the request fixes it."""


@dataclass(frozen = True)
class ConstraintSpec:
    grammar: str
    schema_json: Optional[str] = None
    gbnf: Optional[str] = None
    reasoning_close: Optional[str] = None
    reasoning_close_marker: Optional[str] = None

    def build(
        self,
        tokenizer,
        *,
        in_reasoning: bool = False,
        strips_special_tokens: bool = False,
    ) -> "GrammarConstraint":
        if in_reasoning:
            if self.reasoning_close is None:
                raise ResponseFormatError(
                    "response_format cannot be honored on this model: the prompt starts "
                    "inside an open reasoning block, and its closing marker "
                    f"{self.reasoning_close_marker!r} cannot both be written by a grammar "
                    "and survive into the reply, so nothing can close the block before the "
                    "document. Send the request with thinking disabled, or load a GGUF "
                    "build of this model."
                )
            if self.gbnf is not None:
                grammar = _cached_gbnf_grammar(self.gbnf, prelude_close = self.reasoning_close)
            else:
                grammar = _cached_grammar(self.schema_json, prelude_close = self.reasoning_close)
        else:
            grammar = self.grammar
        return GrammarConstraint(
            grammar,
            tokenizer,
            allows_reasoning = in_reasoning,
            strips_special_tokens = strips_special_tokens,
            json_document = self.gbnf is None,
        )


def build_constraint(
    response_format,
    tokenizer,
    prompt,
    *,
    reasoning_markers = None,
    tools = None,
    reasoning_is_extracted: bool = False,
    reply_keeps_special_tokens: bool = False,
) -> Optional["GrammarConstraint"]:
    markers = _reasoning_markers(tokenizer, reasoning_markers, tools)
    spec = constraint_spec_from_response_format(
        response_format,
        tokenizer,
        reasoning_markers = markers,
        reply_keeps_special_tokens = reply_keeps_special_tokens,
        accepts_grammar = True,
    )
    if spec is None:
        return None
    from core.inference.chat_template_helpers import prompt_opens_reasoning_channel

    return spec.build(
        tokenizer,
        in_reasoning = (reasoning_is_extracted and prompt_opens_reasoning_channel(prompt, markers)),
        strips_special_tokens = not reply_keeps_special_tokens,
    )


def constraint_spec_from_response_format(
    response_format,
    tokenizer = None,
    *,
    reasoning_markers = None,
    reply_keeps_special_tokens: bool = False,
    accepts_grammar: bool = False,
) -> Optional[ConstraintSpec]:
    """``accepts_grammar`` admits the route's GBNF form, which public validation never does."""
    if response_format is None:
        return None
    if not isinstance(response_format, dict):
        raise ResponseFormatError("response_format must be an object with a 'type' field")
    format_type = response_format.get("type")
    if format_type not in SUPPORTED_RESPONSE_FORMAT_TYPES and not (
        accepts_grammar and format_type == GRAMMAR_FORMAT_TYPE
    ):
        raise ResponseFormatError(
            f"unsupported response_format type {format_type!r}; supported: "
            + ", ".join(SUPPORTED_RESPONSE_FORMAT_TYPES)
        )
    if format_type == "text":
        if response_format != {"type": "text"}:
            raise ResponseFormatError(
                "unsupported members on a text response_format: "
                + ", ".join(sorted(k for k in response_format if k != "type"))
            )
        return None
    if not LLGUIDANCE_AVAILABLE:
        raise ResponseFormatError(MISSING_ENGINE_MESSAGE)

    gbnf = schema_json = None
    if format_type == GRAMMAR_FORMAT_TYPE:
        gbnf = response_format.get("grammar")
        grammar = grammar_from_gbnf(gbnf)
    elif format_type == "json_object":
        supplied = response_format.get("schema")
        if supplied is not None:
            supplied = _require_schema_object(
                supplied,
                "response_format type 'json_object' requires a 'schema' member to be a "
                "JSON Schema object",
            )
        # Absent, null and empty mean this format's own object promise, not llguidance's any-JSON `{}`.
        schema_json = _canonical_schema_json(supplied or {"type": "object"})
    else:
        schema_json = _canonical_schema_json(_json_schema_from_response_format(response_format))
    if schema_json is not None:
        grammar = _cached_grammar(schema_json, prelude_close = None)

    markers = tuple(reasoning_markers) if reasoning_markers else None
    return ConstraintSpec(
        grammar = grammar,
        schema_json = schema_json,
        gbnf = gbnf,
        reasoning_close = _marker_reference(
            tokenizer, markers[1], reply_keeps_special_tokens = reply_keeps_special_tokens
        )
        if markers
        else None,
        reasoning_close_marker = markers[1] if markers else None,
    )


def _json_schema_from_response_format(response_format: dict) -> dict:
    wrapper = response_format.get("json_schema")
    if isinstance(wrapper, dict):
        schema = wrapper.get("schema")
    elif wrapper is None:
        schema = response_format.get("schema")
    else:
        schema = None
    return _require_schema_object(
        schema,
        "response_format type 'json_schema' requires json_schema.schema to be a "
        "JSON Schema object",
    )


def _require_schema_object(schema, message: str) -> dict:
    if not isinstance(schema, dict):
        raise ResponseFormatError(message)
    return schema


def grammar_from_json_schema(schema: dict) -> str:
    if not LLGUIDANCE_AVAILABLE:
        raise ResponseFormatError(MISSING_ENGINE_MESSAGE)
    return _cached_grammar(_canonical_schema_json(schema), prelude_close = None)


def grammar_from_gbnf(gbnf: str) -> str:
    """A llama.cpp GBNF grammar as an llguidance one."""
    if not LLGUIDANCE_AVAILABLE:
        raise ResponseFormatError(MISSING_ENGINE_MESSAGE)
    try:
        digest = hashlib.sha256(gbnf.encode("utf-8")).hexdigest()
    except UnicodeEncodeError as exc:
        raise ResponseFormatError(f"invalid grammar: {exc}") from exc
    return _memoized(f"{LLGUIDANCE_VERSION}:gbnf:{digest}", lambda: _compile_gbnf(gbnf))


_GBNF_ESCAPES = {"n": "\n", "r": "\r", "t": "\t"}


def _gbnf_to_lark(gbnf: str) -> str:
    """llguidance's GBNF conversion, reading escapes, classes, names and ``.`` as llama.cpp does."""
    from llguidance import gbnf_to_lark as converter

    class Parser(converter.GrammarParser):
        def _parse_char(self, pos):
            if pos.peek(2) == "\\-":
                return "\\-", pos.advance(2)
            char, end = super()._parse_char(pos)
            if char[:2] in ("\\x", "\\u", "\\U"):
                return f"\\x{{{int(char[2:] or '0', 16):x}}}", end
            return char, end

    def references(node):
        for child in node.children():
            if isinstance(child, converter.RuleRefNode):
                yield child
            yield from references(child)

    rules = Parser().parse(gbnf)
    # llguidance's converter reserves "start" for the root and folds case, unlike llama.cpp.
    names = {name: name if name == "root" else f"r{i}_{name}" for i, name in enumerate(rules)}
    for rule in rules.values():
        for ref in references(rule):
            if ref.name not in names:
                raise ValueError(f"rule '{ref.name}' is not defined")
            ref.name = names[ref.name]
        rule.name = names[rule.name]
    rules = {rule.name: rule for rule in rules.values()}
    converter.resolve(rules)
    pending = [rule.alternatives for rule in rules.values()]
    while pending:
        node = pending.pop()
        if isinstance(node, converter.LiteralNode):
            chars = re.findall(r"\\x\{\w+\}|\\.|.", node.value, re.S)
            text = "".join(map(_gbnf_char, chars)).encode("utf-16", "surrogatepass")
            text = json.dumps(text.decode("utf-16", "surrogatepass"), ensure_ascii = False)[1:-1]
            node.value = text.replace("\x7f", "\\u007f")  # The lark lexer rejects a raw DEL.
        elif isinstance(node, converter.RegexNode):
            node.rx = "(?s:.)" if node.rx == "." else _gbnf_class_regex(node.rx)
        elif isinstance(node, converter.RepetitionNode):
            if isinstance(node.node, converter.RepetitionNode):
                node.node = converter.SequenceNode([node.node])
        pending.extend(node.children())
    ordered = sorted(rules.values(), key = lambda rule: rule.order)
    return "%llguidance {}\n\n" + "\n\n".join(str(rule) for rule in ordered) + "\n"


def _gbnf_char(token: str) -> str:
    if token.startswith("\\x{"):
        return chr(int(token[3:-1], 16))
    if token.startswith("\\"):
        return _GBNF_ESCAPES.get(token[1], token[1])
    return token


def _gbnf_class_regex(rx: str) -> str:
    """A GBNF class read item by item as llama.cpp reads it, so llguidance sees no ``&&``/``--``."""
    tokens = re.findall(r"\\x\{\w+\}|\\.|.", rx[1:-1], re.S)
    negated = tokens[:1] == ["^"]
    items, i = [], int(negated)
    while i < len(tokens):
        ranged = i + 2 < len(tokens) and tokens[i + 1] == "-"
        first, last = (ord(_gbnf_char(t)) for t in (tokens[i], tokens[i + 2 if ranged else i]))
        i += 3 if ranged else 1
        if first <= last:
            items.append(f"\\x{{{first:x}}}-\\x{{{last:x}}}")
    if not items and len(tokens) > negated:  # llama.cpp reads descending ranges as empty.
        items, negated = ["\\x{0}-\\x{10ffff}"], not negated
    return ("[^" if negated else "[") + "".join(items) + "]"


def _compile_gbnf(gbnf: str) -> str:
    try:
        grammar = _llg.LLMatcher.grammar_from_lark(_gbnf_to_lark(gbnf))
    except Exception as exc:
        raise ResponseFormatError(f"invalid grammar: {exc}") from exc
    error = _llg.LLMatcher.validate_grammar(grammar)
    if error:
        raise ResponseFormatError(f"invalid grammar: {error}")
    return grammar


def _reserved_token_text(tokenizer, token_id: int) -> str:
    try:
        return str(_unwrap_hf_tokenizer(tokenizer).convert_ids_to_tokens(int(token_id)))
    except Exception:
        return f"token {int(token_id)}"


def _reasoning_markers(
    tokenizer,
    markers = None,
    tools = None,
) -> Optional[tuple]:
    if markers:
        return tuple(markers)
    if tokenizer is None:
        return None
    from core.inference.chat_template_helpers import detect_reasoning_channel_markers

    try:
        return detect_reasoning_channel_markers(tokenizer, tools = tools) or _THINK_MARKERS
    except Exception:
        return None


def _marker_reference(tokenizer, marker: str, *, reply_keeps_special_tokens: bool) -> Optional[str]:
    if tokenizer is None:
        return None
    inner = _unwrap_hf_tokenizer(tokenizer)
    try:
        ids = inner.encode(marker, add_special_tokens = False)
        if len(ids) != 1:
            return None
        survives = reply_keeps_special_tokens or (
            inner.decode(ids, skip_special_tokens = True) == marker
        )
    except Exception:
        return None
    return marker if survives else None


class GrammarConstraint:
    def __init__(
        self,
        grammar: str,
        tokenizer,
        *,
        allows_reasoning: bool = False,
        strips_special_tokens: bool = False,
        json_document: bool = False,
    ):
        self._grammar = grammar
        self._json_document = json_document
        self._tokenizer = tokenizer
        self._matcher = None
        self._bitmask = None
        self._stop_ids = ()
        self._stripped_ids = ()
        self._strips_special_tokens = strips_special_tokens
        self._dropped_ids = None
        self._runtime_stops = None
        self._settled = None
        self._drafted = []
        self._deferred = {}
        self._resumed = None
        self.allows_reasoning = allows_reasoning

    def _bind(self, n_vocab: int) -> None:
        self._stop_ids = (
            tuple(sorted({int(i) for i in self._runtime_stops if 0 <= int(i) < int(n_vocab)}))
            if self._runtime_stops
            else _runtime_stop_ids(self._tokenizer, n_vocab) or ()
        )
        if self._strips_special_tokens:
            # llguidance may spell a literal with a special id that this decode would delete.
            self._stripped_ids = _stripped_special_ids(
                self._tokenizer, n_vocab, self._stop_ids, self._dropped_ids
            )
        ll_tokenizer = _cached_ll_tokenizer(self._tokenizer, n_vocab, self._stop_ids or None)
        matcher = _llg.LLMatcher(ll_tokenizer, self._grammar)
        error = matcher.get_error()
        if error:
            raise ResponseFormatError(f"response_format grammar rejected: {error}")
        if self._resumed:
            # Greedy keeps <think> as text; llama-server refuses a partial that begins no document.
            resumed = self._resumed.lstrip()
            for text in dict.fromkeys((resumed, _unescaped(resumed))):
                continued = matcher.deep_copy()
                if continued.consume_tokens(ll_tokenizer.greedy_tokenize(text)):
                    matcher = continued
                    break
            else:
                raise ResponseFormatError(
                    "response_format cannot continue the partial assistant message as a document"
                )
        self._matcher = matcher
        self._bitmask = _llg_mlx.allocate_token_bitmask(1, n_vocab)

    def mask_logits(self, logits):
        if self._matcher is None:
            self._bind(int(logits.shape[-1]))
        _llg_mlx.fill_next_token_bitmask(self._matcher, self._bitmask)
        forced_stop = self._stop_offered_as_text()
        if forced_stop is not None:
            raise ResponseFormatError(self._desync_message(forced_stop))
        self._forbid_stripped_ids()
        masked = _llg_mlx.apply_token_bitmask(logits.reshape(1, -1), self._bitmask)
        return masked.reshape(logits.shape)

    def resume(self, text: str) -> None:
        # llama-server resumes a partial JSON document; a raw grammar applies to new tokens only.
        if self._json_document:
            self._resumed = text

    def stops_on(self, ids) -> None:
        """The ids the decode loop really ends on, when the tokenizer alone cannot say."""
        self._runtime_stops = tuple(ids or ()) or None

    def decoded_dropping(self, ids = None) -> None:
        """The special ids the reply's decoder removes; None means every special id."""
        self._strips_special_tokens = True
        self._dropped_ids = None if ids is None else frozenset(int(i) for i in ids)

    def _forbid_stripped_ids(self) -> None:
        offered = [i for i in self._stripped_ids if self._mask_allowed(i)]
        if not offered:
            return
        import numpy as np

        words = self._bitmask.view(np.uint32)
        for token_id in offered:
            words[0, token_id // 32] &= np.uint32(~(1 << (token_id % 32)) & 0xFFFFFFFF)
        if not words[0].any():
            raise ResponseFormatError(self._desync_message(offered[0]))

    def _stop_offered_as_text(self) -> Optional[int]:
        if not self._stop_ids or self._matcher.is_stopped() or self._matcher.is_accepting():
            return None
        return next((i for i in self._stop_ids if self._mask_allowed(i)), None)

    def advance(self, token_id: int) -> None:
        if self._matcher is None:
            raise GrammarDesyncError("guided decoding advanced before the grammar was bound")
        if self._matcher.is_stopped():
            return
        self._matcher.consume_token(int(token_id))
        error = self._matcher.get_error()
        if error:
            if self._mask_allowed(int(token_id)):
                raise ResponseFormatError(self._desync_message(int(token_id)))
            raise GrammarDesyncError(f"guided decoding desynced on token {int(token_id)}: {error}")

    def follow(self, drafted) -> bool:
        kept = _common_prefix(self._drafted, drafted)
        rest = drafted[kept:]
        if kept < len(self._drafted):
            self._matcher, self._settled, self._drafted, rest = self._settled, None, [], drafted
            self._deferred = {
                depth: error for depth, error in self._deferred.items() if depth <= kept
            }
        if not rest:
            return True
        if self._settled is None:
            # llguidance's rollback misrestores a max_tokens rule (the prelude) and an end token.
            self._settled, self._matcher = self._matcher, self._matcher.deep_copy()
        admitted = self._matcher.try_consume_tokens(rest)
        self._drafted.extend(rest[:admitted])
        return admitted == len(rest)

    def mask_ahead(self, logits):
        try:
            return self.mask_logits(logits)
        except ResponseFormatError as error:
            self._deferred.setdefault(len(self._drafted), error)
            return logits

    def commit(self, tokens) -> None:
        reached = [
            depth for depth in self._deferred if depth <= _common_prefix(self._drafted, tokens)
        ]
        if reached:
            raise self._deferred[min(reached)]
        if self._settled is not None:
            self._matcher, self._settled = self._settled, None
        self._drafted, self._deferred = [], {}
        for token_id in tokens:
            if self._matcher is not None and not self._matcher.is_stopped():
                if self._matcher.try_consume_tokens([int(token_id)]):
                    continue
                _llg_mlx.fill_next_token_bitmask(self._matcher, self._bitmask)
            self.advance(token_id)

    def _mask_allowed(self, token_id: int) -> bool:
        try:
            import numpy as np
            word = int(np.asarray(self._bitmask)[0, token_id // 32])
        except Exception:
            return False
        return bool(word >> (token_id % 32) & 1)

    def _desync_message(self, token_id: int) -> str:
        reserved = _reserved_token_text(self._tokenizer, token_id)
        return (
            f"response_format could not be honored: the reply reached a point where the "
            f"schema allows only the text {reserved!r}, which this model reserves as a "
            "control token and no grammar can spell as ordinary text. Remove that value "
            "from the schema."
        )


def _common_prefix(held, tokens) -> int:
    kept = 0
    for a, b in zip(held, tokens):
        if a != b:
            break
        kept += 1
    return kept


def make_grammar_logits_processor(constraint: GrammarConstraint):
    """Each call commits its history until ``settle`` is first called; then only ``settle`` does."""
    state = {"seen": None, "committed": None}

    def _processor(tokens, logits):
        seen, committed = state["seen"], state["committed"]
        if seen is None or committed is None:
            import mlx.core as mx

            unseen = None if seen is None else tokens[seen:]
            # Queued apart, so reading the new tokens waits for the last sample but not for this forward,
            # which then runs on the GPU while the host advances the matcher and fills the mask.
            if unseen is not None:
                mx.async_eval(unseen)
            mx.async_eval(logits)
            if unseen is not None:
                for token_id in unseen.tolist():
                    constraint.advance(int(token_id))
            state["seen"] = int(tokens.shape[0])
        elif not constraint.follow(tokens[committed:].tolist()):
            return logits
        elif int(tokens.shape[0]) > committed:
            return constraint.mask_ahead(logits)
        return constraint.mask_logits(logits)

    def settle(tokens):
        start = state["seen"] if state["committed"] is None else state["committed"]
        constraint.commit(tokens[start:].tolist())
        state["committed"] = int(tokens.shape[0])

    _processor.settle = settle
    return _processor


# Bounded, strong-reference caches, so a recycled id() cannot alias a live entry.

_GRAMMAR_CACHE: "OrderedDict[str, str]" = OrderedDict()
_GRAMMAR_CACHE_MAX = 64
_GRAMMAR_CACHE_MAX_BYTES = 8 << 20
_TOKENIZER_CACHE: "OrderedDict[tuple, tuple]" = OrderedDict()
_TOKENIZER_CACHE_MAX = 4
_CACHE_LOCK = threading.Lock()


def _canonical_schema_json(schema: dict) -> str:
    try:
        sent = json.loads(json.dumps(schema))
        options = sent.get("x-guidance")
        if options is None or isinstance(options, dict):
            sent["x-guidance"] = {"lenient": True, **(options or {})}
        shaped = _in_llama_cpp_shape(json.loads(json.dumps(sent)))
        sent_json, shaped_json = (
            json.dumps(_canonical_key_order(s), separators = (",", ":")) for s in (sent, shaped)
        )
    except (TypeError, ValueError) as exc:
        raise ResponseFormatError(f"response_format schema is not JSON-serializable: {exc}")
    try:
        _cached_grammar(shaped_json, prelude_close = None)
    except ResponseFormatError:
        # The llama.cpp shape can make a composed schema unsatisfiable: serve it as sent.
        return sent_json
    return shaped_json


_SUBSCHEMA_KEYS = frozenset(
    {"additionalProperties", "items", "prefixItems", "additionalItems", "anyOf", "oneOf", "allOf"}
    | {"not", "if", "then", "else", "contains", "propertyNames"}
)
_SUBSCHEMA_MAP_KEYS = frozenset({"properties", "patternProperties", "$defs", "definitions"})
# _SUBSCHEMA_KEYS is every schema position; _BUILT_KEYS only those that build a document.
_BUILT_KEYS = frozenset({"additionalProperties", "items", "prefixItems", "anyOf", "oneOf", "allOf"})
_BUILT_KEYS |= {"properties"}
_STRING_KEYWORDS = frozenset({"pattern", "minLength", "maxLength"})
_LITERALS = frozenset({"const", "enum"})
# llama.cpp writes only these of a node, never its type or format.
_CHOOSES = frozenset({"$ref", "anyOf", "oneOf", "allOf"})
_DEFINITION = re.compile(r"#/(\$defs|definitions)/[^/]+")
# What says which keys an object holds, so closing it, or a part composed with it, could contradict.
_KEEPS_OPEN = frozenset({"additionalProperties", "minProperties"})
# llguidance intersects these with any _INTERSECTED keyword beside them, nested parts included.
_INTERSECTING = frozenset({"allOf", "anyOf", "oneOf", "$ref", "patternProperties"})
_INTERSECTED = _KEEPS_OPEN | {"properties", "required", "type"}
_INTERSECTED |= {"items", "prefixItems", "minItems", "maxItems"}
_ENFORCED_KEYS = _BUILT_KEYS | {"patternProperties", "additionalItems"}
_UUID = "-".join(f"[0-9a-fA-F]{{{n}}}" for n in (8, 4, 4, 4, 12))
_LLAMA_CPP_FORMATS = ("date", "time", "date-time", "uuid", *(f"uuid{i}" for i in range(1, 6)))


def _canonical_key_order(node):
    # Property order and const or enum key order are the document's own, so only keywords sort.
    if not isinstance(node, dict):
        return node
    canonical = {}
    for key, child in sorted(node.items()):
        if key in _SUBSCHEMA_MAP_KEYS and isinstance(child, dict):
            names = child.items() if key == "properties" else sorted(child.items())
            child = {name: _canonical_key_order(sub) for name, sub in names}
        elif key in _SUBSCHEMA_KEYS:
            child = (
                [_canonical_key_order(sub) for sub in child]
                if isinstance(child, list)
                else _canonical_key_order(child)
            )
        canonical[key] = child
    return canonical


def _in_llama_cpp_shape(schema: dict) -> dict:
    """The schema in the shape llama.cpp's converter gives a GGUF reply (property order, closed
    objects, its uuid pattern), never admitting a document the schema itself rejects."""
    _hoist_references(schema)
    shapeable = _shapeable(schema)
    # Before 2020-12, llguidance reads a tuple only as an items array.
    legacy = re.search(r"draft-0|2019-09", str(schema.get("$schema", ""))) is not None
    for node in shapeable:
        _shape_node(node, legacy)
        if "type" not in node and not _CHOOSES & node.keys():
            implied = _implied_type(node)
            if implied is not None:
                node["type"] = implied
        declared, required = node.get("properties"), node.get("required")
        required = required if isinstance(required, list) else []
        if isinstance(declared, dict) and not _KEEPS_OPEN & node.keys():
            # A required key the object does not declare stays allowed.
            if set(required) <= declared.keys():
                node["additionalProperties"] = False
        if isinstance(declared, dict):
            node["properties"] = dict(
                sorted(declared.items(), key = lambda kv: kv[0] not in required)
            )
    return schema


def _shapeable(schema: dict) -> list:
    # Shaping a node changes it at every use, so only nodes llama.cpp builds and llguidance reaches
    # through nothing else (an allOf part, a pattern, an intersection, a literal) are shaped.
    def edges(node):
        plain, built, other = _plain(node), [], []
        for key in _ENFORCED_KEYS & node.keys():
            value = node[key]
            if key in _SUBSCHEMA_MAP_KEYS:
                value = list(value.values()) if isinstance(value, dict) else []
            children = value if isinstance(value, list) else [value]
            (built if plain and key in _BUILT_KEYS - {"allOf"} else other).extend(children)
        ref = node.get("$ref")
        if isinstance(ref, str):
            if ref != "#" and not _DEFINITION.fullmatch(ref):
                raise LookupError(ref)
            (built if plain else other).append(
                schema if ref == "#" else _resolve_pointer(schema, ref)
            )
        return [c for c in built if isinstance(c, dict)], [c for c in other if isinstance(c, dict)]

    try:
        seen, pending, reached = {}, [schema], []
        while pending:
            node = pending.pop()
            if id(node) not in seen:
                seen[id(node)] = node
                built, other = edges(node)
                pending += built
                reached += other
        tainted, pending = set(), reached
        while pending:
            node = pending.pop()
            if id(node) not in tainted:
                tainted.add(id(node))
                pending += sum(edges(node), [])
    except LookupError:  # A reference this walk cannot follow may reach any node.
        return []
    return [n for n in seen.values() if id(n) not in tainted and _plain(n)]


def _plain(node: dict) -> bool:
    # llama.cpp writes only a literal; llguidance also intersects these parts and reads the tuple.
    parts, items = _INTERSECTING & node.keys(), node.get("items")
    return not (
        _LITERALS & node.keys()
        or (parts and (len(parts) > 1 or _INTERSECTED & node.keys()))
        or ("prefixItems" in node and (items is True or isinstance(items, dict)))
    )


def _unescaped(text: str) -> str:
    # llguidance writes only control characters as \uXXXX, and a quote or backslash as \" or \\.
    def literal(match):
        try:
            char = json.loads(f'"{match.group(0)}"')
        except ValueError:
            return match.group(0)
        if char in '"\\':
            return "\\" + char
        plain = " " <= char != "\x7f" and not "\ud800" <= char <= "\udfff"
        return char if plain else match.group(0)

    pair = r"u[dD][89abAB][0-9a-fA-F]{2}\\u[dD][c-fC-F][0-9a-fA-F]{2}"
    return re.sub(rf"\\(?:{pair}|u[0-9a-fA-F]{{4}}|.)", literal, text)


def _hoist_references(schema: dict) -> None:
    # llama.cpp resolves a reference in the client's whole schema, so a target that is not a whole
    # definition gets a copy in $defs, which shaping the node it points into cannot change.
    defs, names, pending = schema.get("$defs"), {}, list(_subschemas(schema))
    if any("$id" in node for node in pending[1:]):
        return  # A nested resource scopes its own references, which llguidance resolves.
    while pending:
        node = pending.pop()
        ref = node.get("$ref")
        if not isinstance(ref, str) or not ref.startswith("#/") or _DEFINITION.fullmatch(ref):
            continue
        if ref not in names:
            target = _resolve_pointer(schema, ref)
            if not isinstance(target, (dict, bool)):
                continue
            if not isinstance(defs, dict):
                defs = schema["$defs"] = {}
            names[ref] = next(f"ref{i}" for i in range(len(defs) + 1) if f"ref{i}" not in defs)
            defs[names[ref]] = json.loads(json.dumps(target))
            if isinstance(defs[names[ref]], dict):
                pending.extend(_subschemas(defs[names[ref]]))
        node["$ref"] = f"#/$defs/{names[ref]}"


def _resolve_pointer(schema: dict, ref: str):
    node = schema
    # RFC 6901 section 6: percent-decode the fragment before splitting it into tokens.
    for part in urllib.parse.unquote(ref[2:]).split("/"):
        part = part.replace("~1", "/").replace("~0", "~")
        if isinstance(node, dict) and part in node:
            node = node[part]
        elif isinstance(node, list) and part.isdigit() and int(part) < len(node):
            node = node[int(part)]
        else:
            return None
    return node


def _shape_node(node: dict, legacy: bool) -> None:
    items = node.get("items")
    # Before 2020-12 prefixItems is unknown, so items: false still forbids every element.
    tuple_items = items if isinstance(items, list) else node.get("prefixItems")
    if legacy and items is False:
        tuple_items = None
    if isinstance(tuple_items, list) and isinstance(node.get("maxItems"), int):
        tuple_items = tuple_items[: node["maxItems"]]
    minimum = node.get("minItems", 0)
    if isinstance(tuple_items, list) and isinstance(minimum, int) and minimum <= len(tuple_items):
        # A tuple holds exactly its listed items, as llama.cpp writes it.
        if isinstance(items, list) or legacy:
            node.update(items = tuple_items, additionalItems = False)
        else:
            node.update(prefixItems = tuple_items, items = False)
        node["minItems"] = len(tuple_items)
        node.pop("maxItems", None)
    uuid = _known_format(node) and node["format"].startswith("uuid")
    if uuid and not ({"pattern"} | _CHOOSES) & node.keys():
        # llguidance knows no uuid1 to uuid5 format, which llama.cpp reads as uuid.
        node["pattern"] = f"^{_UUID}$"
        del node["format"]


def _known_format(node: dict) -> bool:
    return node.get("format") in _LLAMA_CPP_FORMATS


def _implied_type(node: dict) -> Optional[str]:
    if "properties" in node or node.get("additionalProperties", True) is not True:
        return "object"
    if {"items", "prefixItems"} & node.keys():
        return "array"
    if _STRING_KEYWORDS & node.keys() or _known_format(node):
        return "string"
    return None


def _subschemas(node: dict):
    yield node
    for key, value in node.items():
        if key in _SUBSCHEMA_MAP_KEYS and isinstance(value, dict):
            children = value.values()
        elif key in _SUBSCHEMA_KEYS:
            children = value if isinstance(value, list) else (value,)
        else:
            continue
        for child in children:
            if isinstance(child, dict):
                yield from _subschemas(child)


def _cached_grammar(schema_json: str, *, prelude_close: Optional[str]) -> str:
    digest = hashlib.sha256(schema_json.encode("utf-8")).hexdigest()
    key = f"{LLGUIDANCE_VERSION}:{prelude_close or ''}:" f"{_PRELUDE_MAX_TOKENS}:{digest}"
    return _memoized(key, lambda: _compile_grammar(schema_json, prelude_close))


def _memoized(key: str, build) -> str:
    with _CACHE_LOCK:
        cached = _GRAMMAR_CACHE.get(key)
        if cached is not None:
            _GRAMMAR_CACHE.move_to_end(key)
            return cached
    grammar = build()
    with _CACHE_LOCK:
        _GRAMMAR_CACHE[key] = grammar
        cached_bytes = sum(len(value) for value in _GRAMMAR_CACHE.values())
        while _GRAMMAR_CACHE and (
            len(_GRAMMAR_CACHE) > _GRAMMAR_CACHE_MAX or cached_bytes > _GRAMMAR_CACHE_MAX_BYTES
        ):
            _, evicted = _GRAMMAR_CACHE.popitem(last = False)
            cached_bytes -= len(evicted)
    return grammar


def _compile_grammar(schema_json: str, prelude_close: Optional[str]) -> str:
    try:
        if prelude_close is None:
            grammar = _llg.LLMatcher.grammar_from_json_schema(schema_json)
        else:
            grammar = _prelude_lark(prelude_close) + f"doc: %json {schema_json}\n"
    except Exception as exc:
        raise ResponseFormatError(f"unsupported JSON Schema: {exc}") from exc
    error = _llg.LLMatcher.validate_grammar(grammar)
    if error:
        raise ResponseFormatError(f"unsupported JSON Schema: {error}")
    return grammar


def _prelude_lark(prelude_close: str) -> str:
    """A reasoning block up to ``prelude_close``, then the ``doc`` rule the caller appends."""
    # No textual closer in reasoning (the route splits there); a {0,N} bound exhausts the lexer.
    closer_rx = re.escape(prelude_close).replace("/", "\\/")
    return (
        "%llguidance {}\n"
        "start: prelude doc\n"
        f"prelude: prelude_text {prelude_close}\n"
        f"prelude_text[max_tokens={_PRELUDE_MAX_TOKENS}]: "
        f"/(.|\\n)*/ & ~/(.|\\n)*{closer_rx}(.|\\n)*/\n"
    )


def _cached_gbnf_grammar(gbnf: str, *, prelude_close: str) -> str:
    digest = hashlib.sha256(gbnf.encode("utf-8")).hexdigest()
    key = f"{LLGUIDANCE_VERSION}:gbnf:{prelude_close}:{_PRELUDE_MAX_TOKENS}:{digest}"
    return _memoized(key, lambda: _compile_gbnf_after_prelude(gbnf, prelude_close))


def _compile_gbnf_after_prelude(gbnf: str, prelude_close: str) -> str:
    # The GBNF keeps its own rule names as a nested grammar, so none can clash with the prelude's.
    grammar = json.dumps(
        {
            "grammars": [
                {"lark_grammar": _prelude_lark(prelude_close) + "doc: @gbnf\n"},
                {"name": "gbnf", "lark_grammar": grammar_from_gbnf(gbnf)},
            ]
        }
    )
    error = _llg.LLMatcher.validate_grammar(grammar)
    if error:
        raise ResponseFormatError(f"invalid grammar: {error}")
    return grammar


def _unwrap_hf_tokenizer(tokenizer):
    import transformers

    if isinstance(tokenizer, transformers.PreTrainedTokenizerFast):
        return tokenizer
    inner = getattr(tokenizer, "_tokenizer", None)
    if isinstance(inner, transformers.PreTrainedTokenizerFast):
        return inner
    inner = getattr(tokenizer, "tokenizer", None)
    if isinstance(inner, transformers.PreTrainedTokenizerFast):
        return inner
    return tokenizer


def _stripped_special_ids(
    tokenizer,
    n_vocab: int,
    stop_ids,
    dropped = None,
) -> tuple:
    inner = _unwrap_hf_tokenizer(tokenizer)
    if dropped is not None:
        ids = set(dropped)
    else:
        # skip_special_tokens drops every added special token, not just all_special_ids.
        try:
            ids = set(getattr(inner, "all_special_ids", None) or ())
            ids.update(
                i
                for i, t in (getattr(inner, "added_tokens_decoder", None) or {}).items()
                if t.special
            )
        except Exception:
            return ()
    # llguidance ends on the runtime stops, or on the tokenizer's own end token when there are none.
    keep = set(stop_ids) if stop_ids else {getattr(inner, "eos_token_id", None)}
    return tuple(sorted({int(i) for i in ids if 0 <= int(i) < int(n_vocab)} - keep))


def _runtime_stop_ids(tokenizer, n_vocab: int) -> Optional[tuple]:
    for obj in (tokenizer, getattr(tokenizer, "tokenizer", None)):
        if obj is None:
            continue
        for ids in (
            getattr(obj, "eos_token_ids", None),
            getattr(getattr(obj, "stopping_criteria", None), "eos_token_ids", None),
        ):
            try:
                found = tuple(sorted({int(i) for i in ids if 0 <= int(i) < int(n_vocab)}))
            except Exception:
                continue
            if found:
                return found
    return None


def _cached_ll_tokenizer(
    tokenizer,
    n_vocab: int,
    stop_ids = None,
):
    stop_ids = stop_ids or _runtime_stop_ids(tokenizer, n_vocab)
    tokenizer = _unwrap_hf_tokenizer(tokenizer)
    key = (id(tokenizer), int(n_vocab), stop_ids)
    with _CACHE_LOCK:
        entry = _TOKENIZER_CACHE.get(key)
        if entry is not None and entry[0] is tokenizer:
            _TOKENIZER_CACHE.move_to_end(key)
            return entry[1]
    ll_tokenizer = _llg_hf.from_tokenizer(
        tokenizer,
        n_vocab = int(n_vocab),
        eos_token = list(stop_ids) if stop_ids else None,
    )
    with _CACHE_LOCK:
        _TOKENIZER_CACHE[key] = (tokenizer, ll_tokenizer)
        while len(_TOKENIZER_CACHE) > _TOKENIZER_CACHE_MAX:
            _TOKENIZER_CACHE.popitem(last = False)
    return ll_tokenizer
