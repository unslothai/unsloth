# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import contextlib
import copy
import ctypes
import functools
import hashlib
import inspect
import json
import operator
import logging
import re
import string
import threading
import time
import weakref
from dataclasses import dataclass
from typing import Any, Optional, Sequence

from core.inference.context_window import LoopNotice

logger = logging.getLogger(__name__)

_UNPARSED = object()

_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"
_GEMMA_THOUGHT_OPEN = "<|channel>thought"
_GEMMA_THOUGHT_CLOSE = "<channel|>"
_GEMMA_TEMPLATE_OPENERS = (
    _GEMMA_THOUGHT_OPEN + "\n",
    _GEMMA_THOUGHT_OPEN + "\\n",
    _GEMMA_THOUGHT_OPEN + _GEMMA_THOUGHT_CLOSE,
)
_INKLING_THOUGHT_OPEN = "<|content_thinking|>"
_INKLING_MESSAGE_END = "<|end_message|>"
_INKLING_TOOL_CALL_OPEN = "<|content_invoke_tool_json|>"
_INKLING_ROLE_OPEN = "<|message_model|>"
_INKLING_TEXT_OPEN = "<|content_text|>"
_INKLING_CONTENT_OPENS = (_INKLING_TEXT_OPEN, _INKLING_THOUGHT_OPEN, _INKLING_TOOL_CALL_OPEN)
_INKLING_BODY_ENDS = (_INKLING_MESSAGE_END, _INKLING_ROLE_OPEN)
_INKLING_HEADER_MAX_LEN = 128

# The first header lacks the prompt's "<|start|>assistant", so headers occur with and without it.
_ATEM_REASONING_RECIPIENT = "self"
_ATEM_REPLY_RECIPIENT = "user"
_ATEM_CLOSE = "<|eom|>"
_ATEM_END_OF_TURN = "<|eot|>"
_ATEM_BLOCK_ENDS = (_ATEM_CLOSE, _ATEM_END_OF_TURN)
_ATEM_BLOCK_END_MAX_LEN = max(len(marker) for marker in _ATEM_BLOCK_ENDS)
_ATEM_GENERATED_THOUGHT_OPENER = f"to={_ATEM_REASONING_RECIPIENT}<|message|>"
_ATEM_GENERATED_REPLY_OPENER = f"to={_ATEM_REPLY_RECIPIENT}<|message|>"
_ATEM_TEMPLATE_OPENER = "<|start|>assistant " + _ATEM_GENERATED_THOUGHT_OPENER
NATIVE_THOUGHT_PAIRS = (
    (_GEMMA_THOUGHT_OPEN, _GEMMA_THOUGHT_CLOSE),
    (_INKLING_THOUGHT_OPEN, _INKLING_MESSAGE_END),
    (_INKLING_ROLE_OPEN + _INKLING_THOUGHT_OPEN, _INKLING_MESSAGE_END),
    *(
        (opener, closer)
        for opener in (_ATEM_GENERATED_THOUGHT_OPENER, _ATEM_TEMPLATE_OPENER)
        for closer in _ATEM_BLOCK_ENDS
    ),
)
INLINE_THOUGHT_PAIRS = ((_THINK_OPEN, _THINK_CLOSE), ("[THINK]", "[/THINK]"), *NATIVE_THOUGHT_PAIRS)
_ATEM_HEADER_PREFIXES = ("<|start|>assistant to=", "to=")
# Not a name cap: keeps the holdback at least as long as any real header.
_ATEM_RECIPIENT_MAX_LEN = 256
_ATEM_HEADER_RE = re.compile(
    r"(?:<\|start\|>assistant )?to=(?P<recipient>[^<\s]{1,%d})<\|message\|>"
    % _ATEM_RECIPIENT_MAX_LEN
)
_ATEM_PARTIAL_TAIL_RE = re.compile(
    r"[^<\s]*(?:<(?:\|(?:m(?:e(?:s(?:s(?:a(?:g(?:e(?:\|)?)?)?)?)?)?)?)?)?)?"
)
_ATEM_HEADER_MAX_LEN = len("<|start|>assistant to=") + _ATEM_RECIPIENT_MAX_LEN + len("<|message|>")
_ATEM_INVOKE_OPEN_RE = re.compile(r'<atem:invoke\b[^>]*?\bname="(?P<name>[^"]+)">')
_ATEM_INVOKE_CLOSE = "</atem:invoke>"
_ATEM_PARAMETER_RE = re.compile(
    r'<atem:parameter\b[^>]*?\bname="(?P<key>[^"]+)"[^>]*?>(?P<value>.*?)</atem:parameter>',
    re.DOTALL,
)
# The template adds this wrapper around calls; the grammar does not model it.
_ATEM_CALLS_ENVELOPE = ("<atem:function_calls>", "</atem:function_calls>")
_ATEM_TAG_START_RE = re.compile(r"</?atem:")
_ATEM_NAME_CHARS = frozenset(string.ascii_letters + string.digits + "_-:")
_ATEM_TAGS = (
    "<atem:function_calls>",
    "</atem:function_calls>",
    "<atem:invoke",
    "</atem:invoke>",
    "<atem:parameter",
    "</atem:parameter>",
)

# Stops user/system/tool markup forging turns (#7066); closed names keep <div>; ASCII file.
_CONTROL_MARKUP = re.compile(
    r"<(?="
    r"\|/?(?:(?:start|end)_(?:header_id|of_role)|tool(?:_call|_response)?"
    r"|tool_calls?(?:_section)?_(?:begin|end)|tool_call_argument_begin"
    r"|tool_call_start"
    r"|end(?:_of_(?:turn|text))?"
    r"|begin_of_text|endoftext"
    r"|header_(?:start|end)|im_(?:start|end|sep|system|middle|user|assistant)"
    r"|User|Assistant|System"
    r"|assistant|constrain|channel|message|eo[tm](?:_id)?|final"
    r"|message_model|content_invoke_tool_json|end_message"
    r"|(?:START|END)_OF_TURN_TOKEN|(?:USER|SYSTEM|CHATBOT)_TOKEN"
    # Reserved media placeholders: an extra one is a hard ValueError in the processor.
    r"|image|audio|video|python_tag"
    r"|fim_prefix|fim_suffix|fim_middle"
    r"|vision_start|vision_end|vision_pad|image_pad|video_pad"
    r"|return|system|start|think|turn|user|call|\")\|?>"
    r"|\uff5c[A-Za-z][A-Za-z\u2581_ \\]{0,39}\uff5c>"
    # <s> and </s> collide with HTML but stay: a live document boundary is worse than a space in a rare <s>.
    r"|/?(?:(?:start|end)_of_turn|tool_(?:call|response)|tools|think|eos|bos|s|sop"
    r"|start_of_image|image_soft_token|audio_soft_token"
    r"|arg_key|arg_value|function|parameter|param|minimax:tool_call|seed:tool_call)>"
    r"|(?:function|parameter)=|(?:function|param(?:eter)?)\s+name=\""
    r"|(?:tool(?:_call|_response)?|channel|turn)\|>"
    r")"
    # "[ARGS]", "[CALL_ID]", "[TOOL_CONTENT]" are absent on purpose: they cannot open a block alone.
    r"|\[(?=/?(?:INST|SYSTEM_PROMPT|AVAILABLE_TOOLS|TOOL_RESULTS|TOOL_CALLS"
    r"|PREFIX|MIDDLE|SUFFIX|gMASK)\])"
    # Anchored on the second "<" so "<SYS>>" and "cout << SYS" stay as typed.
    r"|(?<=<)<(?=/?SYS>>)"
)

# For client-controlled assistant replay; think, channel and tool markup stays for re-rendering.
_TURN_BOUNDARY_MARKUP = re.compile(
    r"<(?="
    r"\|/?(?:(?:start|end)_(?:header_id|of_role)"
    r"|im_(?:start|end|sep|system|middle|user|assistant)"
    r"|User|Assistant|System"
    r"|end(?:_of_(?:turn|text))?|eo[tm](?:_id)?|header_(?:start|end)"
    r"|begin_of_text|endoftext"
    r"|(?:START|END)_OF_TURN_TOKEN|(?:USER|SYSTEM|CHATBOT)_TOKEN"
    # A replayed media placeholder has no processor media behind it.
    r"|image|audio|video|python_tag"
    r"|fim_prefix|fim_suffix|fim_middle"
    r"|vision_start|vision_end|vision_pad|image_pad|video_pad"
    # Tool result/catalog markup forges trusted context; call spellings are the assistant's own.
    r"|tool_response|tool"
    r"|assistant|return|system|start|turn|user|call)\|?>"
    r"|\uff5c(?:User|Assistant|(?:begin|end)\u2581of\u2581sentence|deepseek_image)\uff5c>"
    r"|/?(?:(?:start|end)_of_turn|eos|bos|s|sop|tool_response|tools"
    r"|start_of_image|image_soft_token|audio_soft_token)>"
    r"|(?:turn|tool_response)\|>"
    r")"
    # Mistral renders assistant text verbatim; TOOL_CALLS is left out since the assistant emits it.
    r"|\[(?=/?(?:INST|SYSTEM_PROMPT|AVAILABLE_TOOLS|TOOL_RESULTS"
    r"|PREFIX|MIDDLE|SUFFIX|gMASK)\])"
    r"|(?<=<)<(?=/?SYS>>)"
)


# Per codec: this text is spoken, so literals like <s> must stay.
_MOSS_TTS_MARKUP = re.compile(
    r"<(?=/?user_inst>|\|(?:im_(?:start|end)|audio(?:_start|_end|_pad)?"
    r"|vision_pad|video_pad)\|>)"
)
_TTS_MARKUP_BY_CODEC = {
    # Only these three: "say <custom_token_999>" is ordinary text here.
    "snac": re.compile(r"<(?=custom_token_[234]>|\|eot_id\|>)"),
    "bicodec": re.compile(
        r"<(?=\|(?:task_tts|(?:start|end)_(?:content|global_token|semantic_token)"
        r"|im_end)\|>|/s>)"
    ),
    "dac": re.compile(
        r"<(?=\|(?:im_(?:start|end)|text_(?:start|end)|audio_(?:start|end)"
        r"|global_features_(?:start|end))\|>)"
    ),
    # CSM tokenizes flat, so a [1] anywhere starts a speaker turn.
    "csm": re.compile(r"\[(?=\d+\])|<(?=\|(?:AUDIO|audio_eos|begin_of_text|end_of_text)\|>)"),
    "higgs_tts2": re.compile(
        r"<(?=\|(?:begin_of_text|end_of_text|start_header_id|end_header_id"
        r"|scene_desc_start|scene_desc_end|eot_id|audio_out_bos|AUDIO_OUT"
        r"|audio_eos|reserved_special_token_6)\|>)"
    ),
    "higgs_tts3": re.compile(r"<(?=\|(?:tts|ref_audio|ref_text|text|audio)\|>)"),
    "minimax_music3": re.compile(
        r"<(?=\|(?:im_(?:start|end)|caption_(?:start|end)|lyrics_(?:start|end)"
        r"|audio_(?:start|end|cfg))\|>)"
    ),
    "moss_tts_local": _MOSS_TTS_MARKUP,
    "moss_tts_nano": _MOSS_TTS_MARKUP,
}
# Unknown codecs get the union of all codec patterns, narrower than the chat sweep.
_TTS_MARKUP_DEFAULT = re.compile(
    "|".join(f"(?:{pattern.pattern})" for pattern in _TTS_MARKUP_BY_CODEC.values())
)


_DELIMITER_SHAPED = re.compile(r"\A(?:<[^\s<>]{1,60}>|\[[^\s\[\]]{1,40}\])\Z")
# Bracket arm skips quotes and digits (Jinja indexing).
_TEMPLATE_DELIMITERS = re.compile(
    '<[A-Za-z_][A-Za-z0-9_.\\-]{0,38}\\s+[A-Za-z_][A-Za-z0-9_.\\-]{0,38}="[^"<>]{0,60}">'
    # Before the single-angle arm, which would match Llama-2's inner "<SYS>".
    "|<</?[A-Za-z_][A-Za-z0-9_.\\-]{0,38}>>"
    "|<[^\\s<>'\"]{1,60}>"
    "|\\[/?[A-Za-z_][A-Za-z0-9_.\\-]{0,38}\\]"
)
_JINJA_COMMENT = re.compile(r"\{#.*?#\}", re.S)
_BLOCK_METADATA = frozenset({"[ARGS]", "[CALL_ID]", "[TOOL_CONTENT]"})
# Phi-3 builds role sentinels by concatenation, so no literal appears.
_DYNAMIC_PIPE_ROLE = re.compile(r"""['"]<\|['"]\s*[+~]|[+~]\s*['"]\|>['"]""")
# Closed list on purpose: broad <|word|> matches re-enable rewrites.
_CONCATENATED_OPENER = re.compile(r"""['"]<(/?[A-Za-z_][A-Za-z0-9_.\-]{0,30})=['"]\s*[+~]""")


_ROLE_NAMES = (
    "system",
    "user",
    "assistant",
    "tool",
    "ipython",
    "function",
    "developer",
    "human",
)
# The name is filled at render time, so any value must match.
_DYNAMIC_OPENER = re.compile(r"\A<(/?[A-Za-z_][A-Za-z0-9_.\-]{0,30})=[^\s<>]*>\Z")
_DYNAMIC_ATTR_OPENER = re.compile(
    r"\A<([A-Za-z_][A-Za-z0-9_.\-]{0,38})\s+([A-Za-z_][A-Za-z0-9_.\-]{0,38})=\"[^\"<>]{0,60}\">\Z"
)


_FULLWIDTH_MARKER = re.compile("\\A<\uff5c([A-Za-z][A-Za-z\u2581_ \\\\]{0,39})\uff5c>\\Z")
_ALIAS_SEPARATORS = "(?:\u2581|\\\\?_| )"


def chat_template_tojson(
    value,
    ensure_ascii = False,
    indent = None,
    separators = None,
    sort_keys = False,
):
    return json.dumps(
        value,
        ensure_ascii = ensure_ascii,
        indent = indent,
        separators = separators,
        sort_keys = sort_keys,
    )


@functools.lru_cache(maxsize = 32)
def compile_runtime_chat_template(template: str, *, trim_blocks: bool = False):
    from jinja2 import nodes
    from jinja2.ext import Extension
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    class GenerationScope(Extension):
        tags = {"generation"}

        def parse(self, parser):
            line = next(parser.stream).lineno
            body = parser.parse_statements(("name:endgeneration",), drop_needle = True)
            return nodes.Scope(body).set_lineno(line)

    def raise_exception(message):
        raise ValueError(message)

    environment = ImmutableSandboxedEnvironment(
        trim_blocks = trim_blocks,
        lstrip_blocks = trim_blocks,
        extensions = ["jinja2.ext.loopcontrols", "jinja2.ext.do", GenerationScope],
    )
    environment.filters["tojson"] = chat_template_tojson
    environment.globals.update(
        raise_exception = raise_exception, strftime_now = lambda fmt: time.strftime(fmt)
    )
    # 9 ** (9 ** 9) is one C call that holds the GIL, so no deadline can stop it.
    environment.intercepted_binops = frozenset({"**"})
    environment.binop_table["**"] = _bounded_power
    return environment.from_string(template)


def _bounded_power(base, exponent):
    if abs(base) > 2**64 or abs(exponent) > 64:
        raise ValueError("power too large for a chat template")
    return base**exponent


class _ProbeExpired(BaseException):
    pass


def render_template_probe(
    template: str,
    timeout: float = 3.0,
    **context,
) -> str:
    result: dict = {}

    def run():
        try:
            compiled = compile_runtime_chat_template(template, trim_blocks = True)
            result["text"] = compiled.render(**context)
        except _ProbeExpired:
            pass
        except BaseException as exc:
            result["error"] = exc

    worker = threading.Thread(target = run, name = "chat-template-probe", daemon = True)
    worker.start()
    worker.join(timeout)
    if worker.is_alive():
        ctypes.pythonapi.PyThreadState_SetAsyncExc(
            ctypes.c_ulong(worker.ident), ctypes.py_object(_ProbeExpired)
        )
        raise TimeoutError("the chat template did not finish rendering")
    if "error" in result:
        raise result["error"]
    return result["text"]


@functools.lru_cache(maxsize = 1)
def _deepseek_opener_pattern():
    try:
        from core.inference.tool_call_parser import (
            _DEEPSEEK_OPEN_RE_SRC,
            TOOL_XML_SIGNALS,
        )
    except Exception:  # pragma: no cover - parser unavailable
        return None
    signals = [
        re.escape(signal)
        for signal in TOOL_XML_SIGNALS
        if isinstance(signal, str) and signal.startswith("<\uff5c") and signal.endswith("\uff5c>")
    ]
    return "|".join([_DEEPSEEK_OPEN_RE_SRC, *signals]) if signals else _DEEPSEEK_OPEN_RE_SRC


def _marker_pattern_source(marker: str) -> str:
    fullwidth = _FULLWIDTH_MARKER.match(marker)
    if fullwidth:
        deepseek = _deepseek_opener_pattern()
        if deepseek is not None and re.fullmatch(deepseek, marker):
            return deepseek
        name = fullwidth.group(1)
        parts = re.split("[\u2581_ ]", name)
        if len(parts) > 1:
            return "<\uff5c" + _ALIAS_SEPARATORS.join(re.escape(p) for p in parts) + "\uff5c>"
    dynamic = _DYNAMIC_OPENER.match(marker)
    if dynamic:
        return "<" + re.escape(dynamic.group(1)) + "=[^\\s<>]*>"
    attr = _DYNAMIC_ATTR_OPENER.match(marker)
    if attr:
        # Loose whitespace: clients may send several spaces for the template's one.
        return "<" + re.escape(attr.group(1)) + "\\s+" + re.escape(attr.group(2)) + '="[^"<>]*">'
    return re.escape(marker)


def _template_strings(chat_template) -> list:
    out: list = []
    if isinstance(chat_template, str):
        out.append(chat_template)
    elif isinstance(chat_template, dict):
        for value in chat_template.values():
            out.extend(_template_strings(value))
    elif isinstance(chat_template, (list, tuple)):
        for entry in chat_template:
            if isinstance(entry, dict):
                out.extend(_template_strings(entry.get("template")))
            else:
                out.extend(_template_strings(entry))
    return out


def delimiter_shaped_tokens(tokens) -> list:
    return [t for t in tokens or () if isinstance(t, str) and _DELIMITER_SHAPED.match(t)]


class ModelMarkup:
    """Markers from this model's template and vocabulary; other families' markup stays byte-exact (#7066)."""

    __slots__ = (
        "control",
        "boundary",
        "markers",
        "rewrite_control",
        "rewrite_boundary",
        # Lets a caller spot the wrong template profile after sanitizing.
        "selected_with_tools",
        "nine_char_tool_call_ids",
    )

    def __init__(
        self,
        markers: set,
        selected_with_tools: bool = False,
        nine_char_tool_call_ids: bool = False,
    ):
        self.markers = markers
        self.selected_with_tools = selected_with_tools
        self.nine_char_tool_call_ids = nine_char_tool_call_ids
        self.control = _alternation(markers)
        # Unrecognised markers count as boundaries, since replayed assistant turns are client text.
        boundary = {
            marker
            for marker in markers
            if _TURN_BOUNDARY_MARKUP.search(marker) or not _CONTROL_MARKUP.search(marker)
        }
        self.boundary = _alternation(boundary)
        # Bound once per profile so a cache keyed on the callable can hit.
        self.rewrite_control = functools.partial(neutralize_control_markup, markup = self)
        self.rewrite_boundary = functools.partial(neutralize_turn_boundary_markup, markup = self)


def _alternation(markers: set):
    """Longest first so no prefix shadows a longer marker."""
    if not markers:
        return None
    return re.compile(
        "|".join(_marker_pattern_source(m) for m in sorted(markers, key = len, reverse = True))
    )


_SPECIAL_TOKEN_VARIABLES = (
    "bos_token",
    "eos_token",
    "pad_token",
    "unk_token",
    "sep_token",
    "cls_token",
    "mask_token",
)


_NINE_CHAR_ID_CHECK = re.compile(
    r"""(?:\b(?:id|tool_call_id)|\[\s*['"](?:id|tool_call_id)['"]\s*\])\s*\|\s*length\s*\)?\s*(?:!=|==|<=|>=|<|>)\s*9\b"""
)
_NINE_CHAR_ID = re.compile(r"[A-Za-z0-9]{9}")
_BASE62 = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"


def _nine_char_id(original: str, attempt: int = 0) -> str:
    digest = hashlib.sha256(f"{attempt}:{original}".encode("utf-8")).digest()
    value = int.from_bytes(digest[:8], "big")
    out = []
    for _ in range(9):
        value, rest = divmod(value, 62)
        out.append(_BASE62[rest])
    return "".join(out)


def model_markup(
    chat_template,
    tokens = None,
    tools = None,
    prefer_tool_use: bool = True,
    specials = None,
) -> Optional[ModelMarkup]:
    """None means nothing is known about the model, so callers sweep all curated patterns."""
    markers: set = set()
    for token in tokens or ():
        if not isinstance(token, str) or not token or token[0] not in "<[":
            continue
        if not _DELIMITER_SHAPED.match(token):
            continue
        if token in _BLOCK_METADATA:
            continue
        # Intersect with the curated pattern: Gemma reserves "<table>" and harvesting it mangled HTML.
        if _CONTROL_MARKUP.search(token):
            markers.add(token)
    known = {token for token in tokens or () if isinstance(token, str)}
    nine_char_ids = False
    # Only the template this request renders with, or a no-tools turn rewrites "<tools>".
    bodies = _selected_template_strings_from_value(
        chat_template, tools, prefer_tool_use = prefer_tool_use
    )
    for body in bodies or _template_strings(chat_template):
        # Blanked, not removed, so offsets for the index check survive.
        body = _JINJA_COMMENT.sub(lambda m: " " * len(m.group(0)), body)
        nine_char_ids = nine_char_ids or bool(_NINE_CHAR_ID_CHECK.search(body))
        expressions = _jinja_expression_spans(body)
        for match in _TEMPLATE_DELIMITERS.finditer(body):
            marker = match.group(0)
            if marker.startswith("[") and _within(expressions, match.start()):
                continue
            if marker in _BLOCK_METADATA:
                continue
            if marker in known or _CONTROL_MARKUP.search(marker):
                markers.add(marker)
        # "{{ bos_token }}" never spells the marker and vocab may lack it: resolve from tokenizer (#7066).
        for name, value in (specials or {}).items():
            if not isinstance(value, str) or not value:
                continue
            if not any(name in code for code in _jinja_code(body)):
                continue
            # Shape, not the curated pattern, to catch unknown-family boundaries.
            if value in known or _DELIMITER_SHAPED.match(value):
                markers.add(value)
        if _DYNAMIC_PIPE_ROLE.search(body):
            markers.update(f"<|{role}|>" for role in _ROLE_NAMES)
        for built in _CONCATENATED_OPENER.findall(body):
            markers.add(f"<{built}=example>")
    return ModelMarkup(markers, bool(tools), nine_char_ids) if markers else None


def _spaced_out(pattern, text: str) -> str:
    if not text or ("<" not in text and "[" not in text):
        return text
    return pattern.sub(r"\g<0> ", text)


def _spaced_out_markers(pattern, text: str) -> str:
    if not text or ("<" not in text and "[" not in text):
        return text
    return pattern.sub(lambda m: m.group(0)[0] + " " + m.group(0)[1:], text)


def neutralize_control_markup(text: str, markup: "ModelMarkup" = None) -> str:
    """Openers are broken with a plain space, since U+2060 can fall back to byte junk."""
    if markup is not None:
        return _spaced_out_markers(markup.control, text) if markup.control else text
    return _spaced_out(_CONTROL_MARKUP, text)


def neutralize_turn_boundary_markup(text: str, markup: "ModelMarkup" = None) -> str:
    if markup is not None:
        return _spaced_out_markers(markup.boundary, text) if markup.boundary else text
    return _spaced_out(_TURN_BOUNDARY_MARKUP, text)


def neutralize_tts_prompt_text(text: str, audio_type = None) -> str:
    return _spaced_out(_TTS_MARKUP_BY_CODEC.get(audio_type, _TTS_MARKUP_DEFAULT), text)


def build_dac_tts_prompt(text: str) -> str:
    return f"<|im_start|>\n<|text_start|>{text}<|text_end|>\n<|audio_start|>\n"


# The prompt reads "{voice}: {text}".
ORPHEUS_VOICES = ("tara", "leah", "jess", "leo", "dan", "mia", "zac", "zoe")


def tts_voice_options(audio_type) -> Optional[list]:
    if audio_type != "snac":
        return None
    return [
        {
            "name": "voice",
            "type": "enum",
            "values": list(ORPHEUS_VOICES),
            "default": None,
            "description": "Orpheus speaker. Leave unset for your own fine-tunes.",
        }
    ]


def tts_prompt_with_voice(text: str, audio_type, audio_options: Optional[dict]) -> str:
    voice = (audio_options or {}).get("voice")
    if audio_type != "snac" or not voice:
        return text
    if voice not in ORPHEUS_VOICES:
        from core.inference.audio_errors import AudioRuntimeError
        raise AudioRuntimeError(
            f"Unknown Orpheus voice. Choose one of: {', '.join(ORPHEUS_VOICES)}.",
            status = 400,
        )
    return f"{voice}: {text}"


def _neutralize_leaves(
    value,
    rewrite,
    warn_on_key_collision: bool = False,
):
    """Iterative so deep client schemas cannot exhaust the stack; on key collision the last value wins."""
    if isinstance(value, str):
        return rewrite(value)
    if not isinstance(value, (dict, list)):
        return value

    order: list = []
    queue: list = [value]
    seen = {id(value)}
    while queue:
        node = queue.pop()
        order.append(node)
        for child in node.values() if isinstance(node, dict) else node:
            if isinstance(child, (dict, list)) and id(child) not in seen:
                seen.add(id(child))
                queue.append(child)

    def _leaf(item):
        return rewrite(item) if isinstance(item, str) else item

    done: dict = {}
    for node in reversed(order):
        if isinstance(node, dict):
            rebuilt: dict = {}
            for key, item in node.items():
                new_key = rewrite(key) if isinstance(key, str) else key
                if warn_on_key_collision and new_key in rebuilt:
                    logger.warning(
                        "Two argument keys neutralize onto %r; keeping the later value.",
                        new_key,
                    )
                rebuilt[new_key] = done[id(item)] if id(item) in done else _leaf(item)
            done[id(node)] = rebuilt
        else:
            done[id(node)] = [done[id(item)] if id(item) in done else _leaf(item) for item in node]
    return done[id(value)]


# Media payloads are opaque only by part type: "data" is a normal key elsewhere.
_TOOL_RESULT_ROLES = frozenset({"tool", "ipython"})
# Gemma-4 maps "assistant" onto "model".
_ASSISTANT_ROLES = frozenset({"assistant", "model"})
_SCHEMA_ROLES = frozenset({"system", "user", "assistant", "tool", "ipython", "developer", "model"})
_MEDIA_PART_TYPES = frozenset(
    {"image", "image_url", "input_image", "input_audio", "audio", "audio_url", "video", "video_url"}
)
_OPAQUE_PART_KEYS = frozenset(
    {
        "image_url",
        "audio_url",
        "video_url",
        "input_audio",
        "image",
        "audio",
        "video",
        "url",
        "data",
        "b64_json",
    }
)


def _redistribute_swept(
    texts: list,
    rewrite,
    contiguous = None,
):
    """A marker is not moved across a media part, or the caption would bind to the wrong item."""
    swept = rewrite("".join(texts))
    pieces: list = []
    inserted: list = []
    position = 0
    for text in texts:
        chars: list = []
        flags: list = []
        consumed = 0
        while consumed < len(text) and position < len(swept):
            same = swept[position] == text[consumed]
            chars.append(swept[position])
            flags.append(not same)
            if same:
                consumed += 1
            position += 1
        pieces.append(chars)
        inserted.append(flags)
    if position < len(swept):
        pieces[-1].extend(swept[position:])
        inserted[-1].extend([True] * (len(swept) - position))
    # Some renderers trim a leading break, letting the opener join the next carrier.
    for index in range(len(pieces) - 1):
        if contiguous is not None and not contiguous[index]:
            continue
        while pieces[index] and inserted[index + 1] and inserted[index + 1][0]:
            pieces[index + 1].insert(0, pieces[index].pop())
            inserted[index + 1].insert(0, inserted[index].pop())
    out = ["".join(chars) for chars in pieces]
    trimmed = "".join(piece.strip() for piece in out)
    return out if rewrite(trimmed) == trimmed else None


def _neutralize_content_parts(
    content: list,
    rewrite,
    media_opaque: bool = True,
):
    """Adjacent text is joined first: a marker split across two parts survives a per-part sweep."""
    parts: list = []
    for part in content:
        if isinstance(part, str):
            parts.append(rewrite(part))
        elif isinstance(part, dict):
            # "type" can be unhashable in untyped request dicts.
            part_type = part.get("type")
            if isinstance(part_type, str) and part_type in _MEDIA_PART_TYPES and media_opaque:
                opaque = {k: v for k, v in part.items() if k in _OPAQUE_PART_KEYS}
                swept = _neutralize_leaves(
                    {k: v for k, v in part.items() if k not in _OPAQUE_PART_KEYS}, rewrite
                )
                parts.append({**swept, **opaque} if opaque else swept)
            else:
                # Every field: tojson templates serialize the part whole.
                parts.append(_neutralize_leaves(part, rewrite))
        else:
            parts.append(part)

    def _text_of(part):
        if isinstance(part, str):
            return part
        if isinstance(part, dict) and isinstance(part.get("text"), str):
            return part["text"]
        return None

    # No part reliably separates text: gemma-4.jinja silently drops unknown media types.
    texts = [_text_of(part) for part in parts]

    def _joinable_runs():
        run = [index for index, text in enumerate(texts) if text is not None]
        if len(run) > 1:
            yield run

    merged: dict = {}
    for carriers in list(_joinable_runs()):
        raw = "".join(texts[index] for index in carriers)
        trimmed = "".join(texts[index].strip() for index in carriers)
        if rewrite(raw) == raw and rewrite(trimmed) == trimmed:
            continue
        run = [texts[index] for index in carriers]
        redistributed = _redistribute_swept(
            run,
            rewrite,
            [carriers[i + 1] == carriers[i] + 1 for i in range(len(carriers) - 1)],
        )
        if redistributed is None:
            # Across a non-text part, moving the opener beats collapsing all text.
            redistributed = _redistribute_swept(run, rewrite)
        if redistributed is None:
            # Last resort: collapsing is safer than a marker surviving a renderer that trims parts.
            redistributed = [rewrite(trimmed)] + [""] * (len(carriers) - 1)
        for index, text in zip(carriers, redistributed):
            part = parts[index]
            merged[index] = text if isinstance(part, str) else {**part, "text": text}
    if not merged:
        return parts
    return [merged.get(index, part) for index, part in enumerate(parts)]


def _differs(new, old) -> bool:
    """RecursionError counts as changed: the client picks the depth (#7066)."""
    try:
        return new != old
    except RecursionError:
        return True


def _neutralize_argument_leaves(value, markup = None):
    rewrite = neutralize_control_markup if markup is None else markup.rewrite_control
    return _neutralize_leaves(value, rewrite, warn_on_key_collision = True)


def _neutralized_arguments(arguments, markup = None):
    """Decode JSON before rewriting so escapes cannot forge a turn; clean input stays byte-identical."""
    if isinstance(arguments, str):
        decoded = safe = _UNPARSED
        try:
            decoded = json.loads(arguments)
            safe = _neutralize_argument_leaves(decoded, markup)
        except (ValueError, TypeError, RecursionError):
            decoded = safe = _UNPARSED
        if decoded is not _UNPARSED:
            # Not "!=": deep comparison recurses in C and can blow the stack.
            if _differs(safe, decoded):
                # ensure_ascii keeps lone surrogates escaped, else the request is unencodable.
                return json.dumps(safe, ensure_ascii = True)
            # Duplicate keys: json.loads keeps the last, but the template renders the raw string.
            rewrite = neutralize_control_markup if markup is None else markup.rewrite_control
            if rewrite(arguments) != arguments:
                return json.dumps(safe, ensure_ascii = True)
            return None
    new_arguments = _neutralize_argument_leaves(arguments, markup)
    return new_arguments if _differs(new_arguments, arguments) else None


def _replayed_ids(msg: dict):
    result_id = msg.get("tool_call_id")
    if isinstance(result_id, str) and result_id:
        yield result_id
    tool_calls = msg.get("tool_calls")
    if isinstance(tool_calls, list):
        for call in tool_calls:
            if isinstance(call, dict):
                call_id = call.get("id")
                if isinstance(call_id, str) and call_id:
                    yield call_id


def _injective_id_map(messages: list, markup = None) -> dict:
    originals: list = []
    seen: set = set()
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        for value in _replayed_ids(msg):
            if value not in seen:
                seen.add(value)
                originals.append(value)
    if markup is not None and markup.nine_char_tool_call_ids:
        return _nine_char_id_map(originals)
    swept = {original: neutralize_control_markup(original, markup) for original in originals}
    # Reserve untouched ids first so a rewritten id never takes one of them.
    taken = {original for original in originals if swept[original] == original}
    mapping: dict = {}
    for original in originals:
        candidate = swept[original]
        if candidate == original:
            continue
        if candidate in taken:
            base, suffix = candidate, 2
            while candidate in taken:
                candidate = f"{base}-{suffix}"
                suffix += 1
            logger.warning(
                "Two replayed tool-call ids break to the same value; disambiguating one "
                "as %r so each call keeps its own result.",
                candidate,
            )
        taken.add(candidate)
        mapping[original] = candidate
    return mapping


def _nine_char_id_map(originals: list) -> dict:
    taken = {original for original in originals if _NINE_CHAR_ID.fullmatch(original)}
    mapping: dict = {}
    for original in originals:
        if _NINE_CHAR_ID.fullmatch(original):
            continue
        attempt = 0
        candidate = _nine_char_id(original)
        while candidate in taken:
            attempt += 1
            candidate = _nine_char_id(original, attempt)
        taken.add(candidate)
        mapping[original] = candidate
    return mapping


def _neutralize_replayed_tool_call(
    tool_calls: list,
    id_map: dict = None,
    markup = None,
) -> list:
    def _field_updates(source: dict) -> dict:
        updates: dict = {}
        name = source.get("name")
        if isinstance(name, str) and name:
            new_name = neutralize_control_markup(name, markup)
            if new_name != name:
                updates["name"] = new_name
        content_type = source.get("content_type")
        if isinstance(content_type, str) and content_type:
            new_content_type = neutralize_control_markup(content_type, markup)
            if new_content_type != content_type:
                updates["content_type"] = new_content_type
        arguments = source.get("arguments")
        if arguments is not None:
            new_arguments = _neutralized_arguments(arguments, markup)
            if new_arguments is not None:
                updates["arguments"] = new_arguments
        return updates

    out: list = []
    for call in tool_calls:
        if not isinstance(call, dict):
            out.append(call)
            continue
        function = call.get("function")
        flat_updates = _field_updates(call)
        nested_updates = _field_updates(function) if isinstance(function, dict) else {}
        # Kimi puts the id in the call envelope; rewrite it like tool_call_id so pairs match.
        id_updates: dict = {}
        call_id = call.get("id")
        if isinstance(call_id, str) and call_id:
            new_call_id = (id_map or {}).get(call_id, call_id)
            if new_call_id != call_id:
                id_updates["id"] = new_call_id
        if not flat_updates and not nested_updates and not id_updates:
            out.append(call)
            continue
        merged = {**call, **flat_updates, **id_updates}
        if nested_updates:
            merged["function"] = {**function, **nested_updates}
        out.append(merged)
    return out


def sweep_cache() -> dict:
    """Caller-owned, so message text is never retained past the request."""
    return {}


def _memoized(rewrite, cache: dict):
    store = cache.get(rewrite)
    if store is None:
        store = cache[rewrite] = {}

    def cached(text: str):
        # Membership test, because a rewrite can legitimately return "".
        if text in store:
            return store[text]
        result = store[text] = rewrite(text)
        return result

    return cached


def neutralize_control_markup_in_messages(
    messages: list,
    cache: dict = None,
    markup = None,
) -> list:
    """Assistant turns keep think and tool markup; other turns lose every marker."""
    if not messages:
        return messages
    changed = False
    out: list = []
    id_map = _injective_id_map(messages, markup)
    for msg in messages:
        if not isinstance(msg, dict):
            out.append(msg)
            continue
        raw_role_value = msg.get("role")
        role = raw_role_value.strip().lower() if isinstance(raw_role_value, str) else ""
        assistant = role in _ASSISTANT_ROLES
        if markup is None:
            rewrite = neutralize_turn_boundary_markup if assistant else neutralize_control_markup
        else:
            rewrite = markup.rewrite_boundary if assistant else markup.rewrite_control
        if cache is not None:
            # Keyed by the bound rewrite, so two models in one process cannot share an entry.
            rewrite = _memoized(rewrite, cache)
        updates: dict = {}
        dropped_keys: set = set()
        raw_role = msg.get("role")
        if isinstance(raw_role, str) and raw_role:
            new_role = neutralize_control_markup(raw_role, markup)
            # Templates compare roles case-sensitively, so a known role is canonicalized.
            if role in _SCHEMA_ROLES and new_role != role:
                new_role = role
            elif role not in _SCHEMA_ROLES:
                wrapped = f"<|{new_role}|>"
                if neutralize_control_markup(wrapped, markup) != wrapped:
                    logger.warning(
                        "Rewriting role %r to 'user': a template that wraps a role in its "
                        "own delimiters would render it as a turn boundary.",
                        new_role,
                    )
                    new_role = "user"
            if new_role != raw_role:
                updates["role"] = new_role
        result_id = msg.get("tool_call_id")
        if isinstance(result_id, str) and result_id:
            new_result_id = id_map.get(result_id, result_id)
            if new_result_id != result_id:
                updates["tool_call_id"] = new_result_id
        name = msg.get("name")
        if isinstance(name, str) and name:
            new_name = neutralize_control_markup(name, markup)
            if new_name != name:
                updates["name"] = new_name
        # Recipient is header-joined, so markup in it could forge a system turn (#7066).
        recipient = msg.get("recipient")
        if isinstance(recipient, str) and recipient:
            new_recipient = neutralize_control_markup(recipient, markup)
            if new_recipient != recipient:
                updates["recipient"] = new_recipient
        # The template wraps reasoning itself, so reasoning gets the full rewrite.
        for field in ("reasoning", "reasoning_content", "thinking"):
            value = msg.get(field)
            if isinstance(value, str) and value:
                new_value = neutralize_control_markup(value, markup)
                if new_value != value:
                    updates[field] = new_value
        # Gemma-4 renders tool_responses names and leaves; it is tool output, so fully rewrite.
        tool_responses = msg.get("tool_responses")
        # Gemma-4 renders tool_responses regardless of role: assistant-only like tool_calls.
        if tool_responses is not None and role not in _ASSISTANT_ROLES:
            logger.warning(
                "Dropping tool_responses from a %r message: templates wrap it as a tool "
                "observation regardless of the role.",
                role or "<missing>",
            )
            dropped_keys.add("tool_responses")
        elif isinstance(tool_responses, list) and tool_responses:
            new_tool_responses = _neutralize_leaves(
                tool_responses,
                neutralize_control_markup if markup is None else markup.rewrite_control,
            )
            if _differs(new_tool_responses, tool_responses):
                updates["tool_responses"] = new_tool_responses
        content = msg.get("content")
        if content:
            new_content = content
            if isinstance(content, str):
                new_content = rewrite(content)
            elif isinstance(content, dict):
                # Llama-3.1 tojson-serializes mapping content, so its values reach the prompt (#7066).
                new_content = _neutralize_leaves(content, rewrite)
            elif isinstance(content, list):
                is_tool_result = role in _TOOL_RESULT_ROLES
                new_content = _neutralize_content_parts(content, rewrite, not is_tool_result)
            if _differs(new_content, content):
                updates["content"] = new_content
        tool_calls = msg.get("tool_calls")
        # Llama-3.1 branches on tool_calls before the role, so other roles drop the field.
        if tool_calls is not None and role not in _ASSISTANT_ROLES:
            logger.warning(
                "Dropping tool_calls from a %r message: templates render it as an "
                "assistant tool-call turn regardless of the role.",
                role or "<missing>",
            )
            dropped_keys.add("tool_calls")
        elif isinstance(tool_calls, list) and tool_calls:
            new_tool_calls = _neutralize_replayed_tool_call(tool_calls, id_map, markup)
            if _differs(new_tool_calls, tool_calls):
                updates["tool_calls"] = new_tool_calls
        if updates or dropped_keys:
            merged = {**msg, **updates}
            for key in dropped_keys:
                merged.pop(key, None)
            out.append(LoopNotice(merged) if isinstance(msg, LoopNotice) else merged)
            changed = True
        else:
            out.append(msg)
    return out if changed else messages


def neutralize_tool_descriptions(
    tools,
    cache: dict = None,
    markup = None,
):
    key = None
    if cache is not None:
        try:
            key = ("catalog", json.dumps(tools, sort_keys = True, default = str))
        except (TypeError, ValueError):
            key = None
        if key is not None and key in cache:
            return cache[key]
    if not tools or not isinstance(tools, list):
        return tools
    out: list = []
    changed = False
    for tool in tools:
        if not isinstance(tool, dict):
            out.append(tool)
            continue
        function = tool.get("function")
        target = function if isinstance(function, dict) and function else tool
        # Check nested and flat names: an empty "function" can sit beside a dispatched flat name.
        name = target.get("name")
        unsafe_name = next(
            (
                candidate
                for candidate in (name, tool.get("name"))
                if isinstance(candidate, str)
                and neutralize_control_markup(candidate, markup) != candidate
            ),
            None,
        )
        if unsafe_name is not None:
            logger.warning(
                "Dropping tool %r from the catalog: function.name carries chat "
                "control markup, which templates render as a turn boundary.",
                unsafe_name,
            )
            changed = True
            continue
        # OpenAI nests the schema under "function"; MCP puts "input_schema" on the entry.
        unsafe = _unsafe_schema_identifier(_schema_roots(tool) + _schema_roots(target), markup)
        if unsafe is not None:
            logger.warning(
                "Dropping tool %r from the catalog: the schema identifier %r carries chat "
                "control markup, and rewriting it would change the contract the model is "
                "told to satisfy while execute_tool still expects the original.",
                name,
                unsafe,
            )
            changed = True
            continue
        new_tool = _neutralize_argument_leaves(tool, markup)
        if not _differs(new_tool, tool):
            out.append(tool)
            continue
        out.append(new_tool)
        changed = True
    result = out if changed else tools
    if key is not None:
        cache[key] = result
    return result


# Machine-valued schema positions reach execute_tool verbatim, so never rewrite them.
_SCHEMA_KEYED_IDENTIFIERS = frozenset(
    {
        "properties",
        "patternProperties",
        "$defs",
        "definitions",
        # dependentRequired and draft-07 "dependencies" also list property names as values.
        "dependentSchemas",
        "dependentRequired",
        "dependencies",
        "$vocabulary",
    }
)
_SCHEMA_KEYED_LIST_IDENTIFIERS = frozenset({"dependentRequired", "dependencies"})
# "pattern" and "default" count too: a grammar would force the model to match a rewritten value.
_SCHEMA_VALUED_IDENTIFIERS = frozenset(
    {
        "enum",
        "const",
        "required",
        "pattern",
        "default",
        "format",
        # contentSchema is left out because the scan reads it.
        "contentEncoding",
        "contentMediaType",
        "discriminator",
        "xml",
        "$ref",
        "$id",
        "$anchor",
        "$schema",
        "$dynamicRef",
        "$dynamicAnchor",
        "$recursiveRef",
        "$recursiveAnchor",
        "id",
    }
)


def _first_unsafe_leaf(value, markup = None):
    stack = [value]
    seen = {id(value)}
    while stack:
        node = stack.pop()
        if isinstance(node, str):
            if neutralize_control_markup(node, markup) != node:
                return node
        elif isinstance(node, dict):
            for key, item in node.items():
                if isinstance(key, str) and neutralize_control_markup(key, markup) != key:
                    return key
                if id(item) not in seen:
                    seen.add(id(item))
                    stack.append(item)
        elif isinstance(node, list):
            for item in node:
                if id(item) not in seen:
                    seen.add(id(item))
                    stack.append(item)
    return None


# Anchor the scan on real schema roots: vendor extension fields are ordinary prose.
_SCHEMA_ROOT_KEYS = (
    "parameters",
    "input_schema",
    "inputSchema",
    "outputSchema",
    "output_schema",
    "returns",
    "response",
)


def _schema_roots(target):
    if not isinstance(target, dict):
        return []
    return [target[key] for key in _SCHEMA_ROOT_KEYS if isinstance(target.get(key), (dict, list))]


# "examples" holds instance samples, never subschemas.
_SCHEMA_INSTANCE_KEYS = frozenset({"examples", "example"})


def _unsafe_schema_identifier(value, markup = None):
    stack = [value]
    seen = {id(value)}
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            for key, item in node.items():
                if key in _SCHEMA_KEYED_IDENTIFIERS and isinstance(item, dict):
                    for name, dependents in item.items():
                        if (
                            isinstance(name, str)
                            and neutralize_control_markup(name, markup) != name
                        ):
                            return name
                        if key in _SCHEMA_KEYED_LIST_IDENTIFIERS and isinstance(dependents, list):
                            for dependent in dependents:
                                if (
                                    isinstance(dependent, str)
                                    and neutralize_control_markup(dependent, markup) != dependent
                                ):
                                    return dependent
                    # Only the VALUES are subschemas: a property named "format" is not the keyword.
                    for value in item.values():
                        if isinstance(value, (dict, list)) and id(value) not in seen:
                            seen.add(id(value))
                            stack.append(value)
                    continue
                elif key in _SCHEMA_VALUED_IDENTIFIERS:
                    # Check every leaf: nested enum or const literals must be reproduced exactly.
                    unsafe = _first_unsafe_leaf(item, markup)
                    if unsafe is not None:
                        return unsafe
                if key in _SCHEMA_INSTANCE_KEYS:
                    continue
                if isinstance(item, (dict, list)) and id(item) not in seen:
                    seen.add(id(item))
                    stack.append(item)
        elif isinstance(node, list):
            for item in node:
                if isinstance(item, (dict, list)) and id(item) not in seen:
                    seen.add(id(item))
                    stack.append(item)
    return None


def forced_tool_name(tool_choice):
    if not isinstance(tool_choice, dict):
        return None
    function = tool_choice.get("function")
    name = function.get("name") if isinstance(function, dict) else tool_choice.get("name")
    return name if isinstance(name, str) and name else None


def catalog_tool_names(tools) -> set:
    names = set()
    for tool in tools or []:
        if not isinstance(tool, dict):
            continue
        function = tool.get("function")
        nested = function.get("name") if isinstance(function, dict) else None
        for name in (nested, tool.get("name")):
            if isinstance(name, str):
                names.add(name)
    return names


def _tokenizer_strings(inner) -> Optional[list]:
    """Chat sentinels can live only in the base vocabulary."""
    out: list = []
    added = getattr(inner, "added_tokens_decoder", None)
    if isinstance(added, dict):
        out.extend(getattr(v, "content", v) for v in added.values())
    vocab = getattr(inner, "get_vocab", None)
    if callable(vocab):
        try:
            out.extend(vocab())
        except Exception:
            pass
    return out or None


def _vocabulary_of(tokenizer) -> Optional[list]:
    inner = getattr(tokenizer, "tokenizer", tokenizer)
    return _tokenizer_strings(inner)


_RENDERER_PROBE_TURN = ({"role": "user", "content": "hi"},)
_RENDERER_PROBE_HISTORY = (
    {"role": "user", "content": "hi"},
    {"role": "assistant", "content": "a", "reasoning_content": "r"},
    {"role": "user", "content": "again"},
)


def renderer_reasoning_flags(target) -> Optional[dict]:
    """Reasoning flags are probed by rendering (signature may be **kwargs); None if enable_thinking has no effect."""
    from core.inference.llama_cpp import _REASONING_EFFORT_SCALE, detect_reasoning_flags

    def render(messages = _RENDERER_PROBE_TURN, **kwargs):
        try:
            out = target.apply_chat_template(
                [dict(m) for m in messages], tokenize = False, add_generation_prompt = True, **kwargs
            )
        except Exception:
            return None
        return out if isinstance(out, str) else None

    on = render(enable_thinking = True)
    off = render(enable_thinking = False)
    if on is None or off is None or on == off:
        return None
    flags = dict(detect_reasoning_flags(None), supports_reasoning = True)
    accepted = {
        level: out
        for level in _REASONING_EFFORT_SCALE
        if level != "none"
        and (out := render(enable_thinking = True, reasoning_effort = level)) is not None
    }
    # A renderer that accepts any string never told us which levels it supports.
    checks_level = render(enable_thinking = True, reasoning_effort = "not-a-level") is None
    if checks_level and len(set(accepted.values())) > 1:
        flags["reasoning_style"] = "enable_thinking_effort"
        flags["reasoning_effort_levels"] = list(accepted)
        flags["reasoning_effort_default"] = next(
            (level for level, out in accepted.items() if out == on), None
        )
    kept = render(_RENDERER_PROBE_HISTORY, enable_thinking = True, preserve_thinking = True)
    dropped = render(_RENDERER_PROBE_HISTORY, enable_thinking = True, preserve_thinking = False)
    if kept is not None and dropped is not None and kept != dropped:
        flags["supports_preserve_thinking"] = True
        flags["preserve_thinking_default"] = True
        if render(_RENDERER_PROBE_HISTORY, enable_thinking = True) != kept:
            flags["adds_earlier_thoughts"] = True
    return flags


_RENDERER_PROBE_TOOL = {
    "type": "function",
    "function": {
        "name": "studio_probe",
        "description": "probe",
        "parameters": {"type": "object", "properties": {"arg": {"type": "string"}}},
    },
}
_RENDERER_PROBE_TOOL_TURNS = (
    {"role": "user", "content": "hi"},
    {
        "role": "assistant",
        "content": "",
        "reasoning_content": "probe_thought",
        "tool_calls": [
            {
                "id": "probe_call",
                "type": "function",
                "function": {"name": "studio_probe", "arguments": {"arg": "probe_value"}},
            }
        ],
    },
    {"role": "tool", "tool_call_id": "probe_call", "content": "probe_result"},
)


def renderer_tool_flags(target) -> Optional[dict]:
    """Tool support counts only if the renderer uses the XML call format the loop parses."""
    try:
        out = target.apply_chat_template(
            [dict(m) for m in _RENDERER_PROBE_TOOL_TURNS],
            tools = [_RENDERER_PROBE_TOOL],
            tokenize = False,
            add_generation_prompt = True,
        )
    except Exception:
        return None
    if not isinstance(out, str):
        return None
    call = "<tool_call>\n<function=studio_probe>\n<parameter=arg>\nprobe_value\n</parameter>"
    if call not in out or '"studio_probe"' not in out or "probe_result" not in out:
        return None
    return {"supports_tools": True, "replays_reasoning_content": "probe_thought" in out}


def mapped_chat_template(model_info: dict, active_model_name):
    """Resolved on a copy: get_chat_template mutates the tokenizer others render with."""
    if not isinstance(model_info, dict):
        return None
    if "mapped_chat_template" in model_info:
        return model_info["mapped_chat_template"]
    mapped = None
    try:
        from utils.datasets import MODEL_TO_TEMPLATE_MAPPER
        from unsloth.chat_templates import get_chat_template

        name = (active_model_name or "").lower()
        if name in MODEL_TO_TEMPLATE_MAPPER:
            source = model_info.get("tokenizer")
            try:
                probe = copy.copy(source)
            except Exception:
                probe = None
            if probe is None:
                return None
            remapped = get_chat_template(probe, chat_template = MODEL_TO_TEMPLATE_MAPPER[name])
            mapped = getattr(remapped, "chat_template", None)
    except Exception as exc:
        logger.debug("Could not resolve the mapped chat template early: %s", exc)
        return None  # unresolved, so retry next turn rather than pinning None
    model_info["mapped_chat_template"] = mapped
    return mapped


_THOUGHT_PROBE_QUESTION = "Studio thought probe question."
_THOUGHT_PROBE_RESULT = "Studio thought probe result."
THOUGHT_PROBE_TOOL = {
    "type": "function",
    "function": {
        "name": "thought_probe",
        "description": "Studio thought probe.",
        "parameters": {"type": "object", "properties": {}},
    },
}


def drops_thinking_after_tool_result(render) -> bool:
    """True if thinking alters the prompt but no thought or reply opens after a tool result."""
    question = [{"role": "user", "content": _THOUGHT_PROBE_QUESTION}]
    after_tool = question + [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_thought_probe",
                    "type": "function",
                    "function": {"name": "thought_probe", "arguments": "{}"},
                }
            ],
        },
        {
            "role": "tool",
            "name": "thought_probe",
            "tool_call_id": "call_thought_probe",
            "content": _THOUGHT_PROBE_RESULT,
        },
    ]

    prompts = {
        (marker, thinking): render(copy.deepcopy(messages), thinking, True)
        for messages, marker in (
            (question, _THOUGHT_PROBE_QUESTION),
            (after_tool, _THOUGHT_PROBE_RESULT),
        )
        for thinking in (True, False)
    }
    bare = render(copy.deepcopy(question), True, False)
    if not isinstance(bare, str) or not all(
        isinstance(p, str) and marker in p for (marker, _), p in prompts.items()
    ):
        return False
    question_on = prompts[_THOUGHT_PROBE_QUESTION, True]
    if question_on == prompts[_THOUGHT_PROBE_QUESTION, False]:
        return False
    if not question_on.startswith(bare):
        return False
    opener = question_on[len(bare) :]

    def _tail(thinking):
        prompt = prompts[_THOUGHT_PROBE_RESULT, thinking]
        return prompt[prompt.rindex(_THOUGHT_PROBE_RESULT) + len(_THOUGHT_PROBE_RESULT) :]

    tool_on = _tail(True)
    return tool_on == _tail(False) and not tool_on.endswith(opener)


def _is_processor(obj) -> bool:
    """Processors render "default", not tool_use, unless a template is named."""
    return getattr(obj, "tokenizer", None) is not None and callable(
        getattr(obj, "apply_chat_template", None)
    )


def chat_render_target(processor, tokenizer = None):
    """Profiling must use this same render target or it misses the tool_use template."""
    if processor is None:
        return tokenizer
    if (
        getattr(processor, "apply_chat_template", None) is None
        or getattr(processor, "chat_template", None) is None
    ):
        nested = getattr(processor, "tokenizer", None)
        return processor if nested is None else nested
    return processor


_TOOLS_VARIABLE = re.compile(r"\btools\b")
# Only evaluated Jinja counts: "{{ 'no tools available' }}" is not a tools read.
_JINJA_CODE = re.compile(r"\{\{(.*?)\}\}|\{%(.*?)%\}", re.S)
# Per-quote and escape aware so a stray apostrophe cannot swallow the expression.
_JINJA_STRING = re.compile(r"'(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\"", re.S)


# Replayed tool calls and outputs count as tool use without a tools read (DeepSeek-R1).
_TOOL_TURN = re.compile(
    # Match access and role tests, not the bare word, which a printed string can contain.
    r"\.tool_calls\b"
    r"|\[\s*['\"]tool_calls['\"]\s*\]"
    r"|['\"]tool_calls['\"]\s+in\b"
    r"|\btool_calls\s+in\b"
    # The quote and bracket in message['role'] sit between "role" and "==".
    r"|role['\"\]\s]*==\s*['\"]tool['\"]"
    r"|['\"]tool['\"]\s*==[\s\['\"]*role"
)


def _jinja_code(body: str):
    for match in _JINJA_CODE.finditer(_JINJA_COMMENT.sub("", body)):
        yield match.group(1) or match.group(2) or ""


def _jinja_expression_spans(body: str) -> tuple:
    """Jinja-evaluated ranges minus string literals, so a "[" inside them is real indexing."""
    spans: list = []
    for match in _JINJA_CODE.finditer(body):
        group = 1 if match.group(1) is not None else 2
        code, start = match.group(group), match.start(group)
        cursor = start
        for literal in _JINJA_STRING.finditer(code):
            spans.append((cursor, start + literal.start()))
            cursor = start + literal.end()
        spans.append((cursor, start + len(code)))
    return tuple(spans)


def _within(spans, index: int) -> bool:
    return any(start <= index < end for start, end in spans)


_ENDRAW = re.compile(r"\{%-?\s*endraw\s*-?%\}")


def _evaluated_spans(template: str) -> tuple:
    """Walks blocks itself: the shared scanner stops at the first }}, even inside literals."""
    spans: list = []
    index, end = 0, len(template)
    verbatim = False
    while index < end - 1:
        if verbatim:
            terminator = _ENDRAW.search(template, index)
            if not terminator:
                break
            index = terminator.end()
            verbatim = False
            continue
        if template[index] != "{" or template[index + 1] not in "{%#":
            index += 1
            continue
        if template[index + 1] == "#":
            closed = template.find("#}", index + 2)
            index = end if closed < 0 else closed + 2
            continue
        closer = "}}" if template[index + 1] == "{" else "%}"
        block: list = []
        cursor = index + 2
        run = cursor
        quote = ""
        closed = False
        while cursor < end:
            char = template[cursor]
            if quote:
                if char == "\\":
                    cursor += 2
                    continue
                if char == quote:
                    quote = ""
                    run = cursor + 1
            elif char in "'\"":
                block.append((run, cursor))
                quote = char
            elif template.startswith(closer, cursor):
                block.append((run, cursor))
                closed = True
                break
            cursor += 1
        if not closed:
            break
        tag = template[index + 2 : cursor].strip().strip("-").strip()
        if closer == "%}" and tag == "raw":
            verbatim = True
        else:
            spans.extend(block)
        index = cursor + 2
    return tuple(spans)


_NUMERIC_MEMBER = re.compile(r"([A-Za-z_]\w*|\)|\])((?:\s*\.\s*\d+)+)")


# The GGUF copy lacks a generation prefix; the safetensors one ends with the bare header.
_INKLING_EFFORT_MACRO = "emit_thinking_effort()"
_INKLING_HEADER_PREFIX = re.compile(
    r"\{%-?\s*if add_generation_prompt\s*-?%\}\s*\{\{-?\s*\""
    + re.escape(_INKLING_ROLE_OPEN)
    + r"\"\s*-?\}\}\s*\{%-?\s*endif\s*-?%\}\s*\Z"
)


def open_inkling_answer_without_thinking(template: Optional[str]) -> Optional[str]:
    """Answer opened at effort "none", else None. Not with tools: the model then only says it can call one."""
    if not template or not (
        _INKLING_EFFORT_MACRO in template and _INKLING_THOUGHT_OPEN in template
    ):
        return None
    if _INKLING_HEADER_PREFIX.search(template):
        opening = _INKLING_TEXT_OPEN
    elif "add_generation_prompt" not in template:
        opening = _INKLING_ROLE_OPEN + _INKLING_TEXT_OPEN
    else:
        return None
    return (
        template.rstrip()
        + '\n{%- if add_generation_prompt and not tools and reasoning_effort is defined and reasoning_effort == "none" -%}'
        + '{{- "'
        + opening
        + '" -}}{%- endif -%}'
    )


def repair_numeric_member_access(template) -> Optional[str]:
    """llama.cpp's Jinja rejects x.0 and silently disables object arguments."""
    if not isinstance(template, str) or not template:
        return None
    spans = _evaluated_spans(template)
    out: list = []
    cursor = 0
    for match in _NUMERIC_MEMBER.finditer(template):
        if not _within(spans, match.start()):
            continue
        out.append(template[cursor : match.start()])
        indices = "".join(f"[{n}]" for n in re.findall(r"\d+", match.group(2)))
        out.append(f"{match.group(1)}{indices}")
        cursor = match.end()
    if not out:
        return None
    out.append(template[cursor:])
    return "".join(out)


def _reads_tools_variable(body: str) -> bool:
    return any(_TOOLS_VARIABLE.search(_JINJA_STRING.sub("", code)) for code in _jinja_code(body))


def _round_trips_tool_calls(body: str) -> bool:
    return any(_TOOL_TURN.search(code) for code in _jinja_code(body))


def _template_reads_tools(
    value,
    tools,
    prefer_tool_use: bool = True,
    require_tools_variable: bool = False,
) -> bool:
    """Replayed tool calls count too, unless require_tools_variable: replay-only templates never showed the tools."""
    bodies = _selected_template_strings_from_value(value, tools, prefer_tool_use = prefer_tool_use)
    if not bodies:
        # Unreadable, not proven silent: emptying the catalog would disable healing broadly.
        return True
    if require_tools_variable:
        return any(_reads_tools_variable(body) for body in bodies)
    return any(_reads_tools_variable(body) or _round_trips_tool_calls(body) for body in bodies)


def _accepts_tools_kwarg(target) -> bool:
    """No probe render: it needs messages and could fail for unrelated reasons."""
    apply = getattr(target, "apply_chat_template", None)
    if apply is None:
        return True
    try:
        parameters = inspect.signature(apply).parameters
    except (TypeError, ValueError):
        return True
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()):
        return True
    return "tools" in parameters


def _renders_tool_schema(
    target,
    template,
    tools,
    template_is_processor: bool = False,
) -> bool:
    """Processors get the stricter test: their render has no native-template fallback."""
    if tools and not _accepts_tools_kwarg(target):
        return False
    value = template or getattr(target, "chat_template", None)
    if not value:
        value = getattr(getattr(target, "tokenizer", None), "chat_template", None)
    is_processor = template_is_processor or _is_processor(target)
    return _template_reads_tools(
        value,
        tools,
        prefer_tool_use = not is_processor,
        require_tools_variable = is_processor,
    )


def renderable_tool_catalog_for_targets(
    tools,
    targets,
    model_info,
    cache = None,
    active_model_name = None,
    template = None,
    template_is_processor: bool = False,
):
    """A tool must survive every target: MLX and transformers can pick different objects."""
    live = [target for target in targets if target is not None]
    if not live:
        # The parent-side mirror has no tokenizer; None takes the curated sweep (#7066).
        return renderable_tool_catalog(
            tools, None, model_info, cache, active_model_name, template, template_is_processor
        )
    catalog = tools
    for target in live:
        catalog = renderable_tool_catalog(
            catalog, target, model_info, cache, active_model_name, template, template_is_processor
        )
        if not catalog:
            return catalog
    return catalog


def renderable_tool_catalog(
    tools,
    tokenizer,
    model_info,
    cache = None,
    active_model_name = None,
    template = None,
    template_is_processor: bool = False,
):
    """Healers rely on the result surviving every template the request could render with."""
    # The mapper installs its template on the TOKENIZER; a processor render never sees it.
    if template is None and not _is_processor(tokenizer):
        template = mapped_chat_template(model_info or {}, active_model_name)
    safe = neutralize_tool_descriptions(
        tools, cache, markup_for_tokenizer(tokenizer, tools, template)
    )
    if not safe:
        return safe

    def _unadvertised():
        logger.info(
            "No chat template this request could select renders tool schemas; text-form "
            "tool calls will be relayed as prose rather than healed."
        )
        return []

    active_renders_tools = _renders_tool_schema(
        tokenizer, template, tools, template_is_processor = template_is_processor
    )
    if (template_is_processor or _is_processor(tokenizer)) and not active_renders_tools:
        return _unadvertised()
    # Resolve, don't read the cache: it is empty on the first request needing the fallback.
    native_tpl = resolve_native_chat_template(
        model_info or {}, active_model_name, (model_info or {}).get("hf_token")
    )
    if not native_tpl:
        return safe if active_renders_tools else _unadvertised()
    if not active_renders_tools and not _template_reads_tools(native_tpl, tools):
        return _unadvertised()
    # Profiled with special tokens: the native render resolves bos_token.
    native = _native_markup_for_tokenizer(tokenizer, native_tpl, tools)
    if native is None:
        return safe
    kept = catalog_tool_names(neutralize_tool_descriptions(tools, cache, native))
    narrowed = [t for t in safe if catalog_tool_names([t]) <= kept]
    return safe if len(narrowed) == len(safe) else narrowed


def reconciled_tool_choice(tool_choice, openai_tools, safe_tools):
    forced = forced_tool_name(tool_choice)
    if forced is None or forced in catalog_tool_names(safe_tools):
        return tool_choice
    if forced not in catalog_tool_names(openai_tools):
        return tool_choice
    logger.warning(
        "Forcing tool %r is no longer possible: it was dropped from the catalog for "
        "carrying chat control markup. Falling back to tool_choice=auto.",
        forced,
    )
    return "auto"


def forced_tool_catalog(tool_choice, tools):
    forced = forced_tool_name(tool_choice)
    if forced is None:
        return []
    return [
        tool
        for tool in tools or []
        if isinstance(tool, dict)
        and isinstance(tool.get("function"), dict)
        and tool["function"].get("name") == forced
    ]


def forced_turn_tools(tool_choice, tools):
    return forced_tool_catalog(tool_choice, tools) or tools


def _tokenizer_objects(tokenizer) -> tuple:
    if tokenizer is None:
        return ()
    nested = getattr(tokenizer, "tokenizer", None)
    return (tokenizer,) if nested is None or nested is tokenizer else (tokenizer, nested)


def _selected_template_strings_from_value(
    template,
    tools = None,
    *,
    prefer_tool_use: bool = True,
) -> tuple[str, ...]:
    tools = tools or None
    if isinstance(template, str):
        return (template,)
    if isinstance(template, (list, tuple)):
        named = {
            entry["name"]: entry["template"]
            for entry in template
            if isinstance(entry, dict)
            and isinstance(entry.get("name"), str)
            and isinstance(entry.get("template"), str)
        }
        if named:
            return _selected_template_strings_from_value(
                named, tools, prefer_tool_use = prefer_tool_use
            )
        return ()
    if not isinstance(template, dict):
        return ()
    if prefer_tool_use and tools and isinstance(template.get("tool_use"), str):
        return (template["tool_use"],)
    if isinstance(template.get("default"), str):
        return (template["default"],)
    values = tuple(value for value in template.values() if isinstance(value, str))
    return values if len(values) == 1 else ()


def _selected_chat_template_strings(tokenizer, tools = None) -> tuple[str, ...]:
    tools = tools or None
    getter = getattr(tokenizer, "get_chat_template", None)
    if callable(getter):
        for kwargs in ({"chat_template": None, "tools": tools}, {"tools": tools}, {}):
            try:
                selected = getter(**kwargs)
            except Exception:
                continue
            if isinstance(selected, str):
                return (selected,)
    # ProcessorMixin uses "default" unless chat_template= names another.
    return _selected_template_strings_from_value(
        getattr(tokenizer, "chat_template", None),
        tools,
        prefer_tool_use = not _is_processor(tokenizer),
    )


def _detect_reasoning_channel_markers_from_templates(
    templates: tuple[str, ...],
) -> Optional[tuple[str, ...]]:
    if any(opener in template for template in templates for opener in _GEMMA_TEMPLATE_OPENERS):
        return _GEMMA_THOUGHT_OPEN, _GEMMA_THOUGHT_CLOSE
    if any(_ATEM_TEMPLATE_OPENER in template for template in templates):
        return _ATEM_REASONING_RECIPIENT, _ATEM_REPLY_RECIPIENT
    if any(_INKLING_THOUGHT_OPEN in template for template in templates):
        return _INKLING_THOUGHT_OPEN, _INKLING_MESSAGE_END
    return None


def detect_reasoning_channel_markers(tokenizer, tools = None) -> Optional[tuple[str, ...]]:
    """Read the template, not names or vocabulary: Gemma tokens alone do not mean a channel."""
    for obj in _tokenizer_objects(tokenizer):
        templates = _selected_chat_template_strings(obj, tools)
        if templates:
            return _detect_reasoning_channel_markers_from_templates(templates)
    return None


def detect_reasoning_channel_markers_from_template(
    template, tools = None
) -> Optional[tuple[str, ...]]:
    return _detect_reasoning_channel_markers_from_templates(
        _selected_template_strings_from_value(template, tools)
    )


def detect_reasoning_channel_markers_from_model_info(
    tokenizer,
    model_info: Optional[dict] = None,
    tools = None,
) -> Optional[tuple[str, ...]]:
    markers = detect_reasoning_channel_markers(tokenizer, tools = tools)
    if markers is not None or not isinstance(model_info, dict):
        return markers

    native_templates = (
        model_info.get("native_chat_template"),
        (model_info.get("chat_template_info") or {}).get("template"),
    )
    for template in native_templates:
        markers = detect_reasoning_channel_markers_from_template(template, tools)
        if markers is not None:
            return markers
    return None


def replays_reasoning_content(
    tokenizer,
    model_info: Optional[dict] = None,
    tools = None,
    template = None,
) -> bool:
    """Read the rendering template: an override hides the cached native one."""
    info = (model_info.get("chat_template_info") or {}) if isinstance(model_info, dict) else {}
    if template is None and tokenizer is None:
        template = info.get("template")
    if template is None and info.get("template") is None:
        # A Python renderer has no template text; the worker probed its tool turns.
        if (info.get("renderer_tools") or {}).get("replays_reasoning_content") is True:
            return True
    if template is not None:
        markers = detect_reasoning_channel_markers_from_template(template, tools)
    else:
        markers = detect_reasoning_channel_markers(tokenizer, tools = tools)
    return markers == (_INKLING_THOUGHT_OPEN, _INKLING_MESSAGE_END)


def calls_are_plain_json(
    model_info: dict,
    tools,
    mapped = None,
) -> bool:
    from core.inference.template_capabilities import calls_in_plain_json, template_supports_tools

    info = model_info.get("chat_template_info") or {}
    # "template" is the model's own one; a reason means the user's was not installed.
    own = model_info.get("chat_template_override_requested") or ""
    if model_info.get("chat_template_override_reason") or not own.strip():
        own = None
    used = mapped or own or info.get("mapped_template") or info.get("template")
    for template in (used, model_info.get("native_chat_template")):
        for body in _selected_template_strings_from_value(template, tools):
            if template_supports_tools(body):
                return calls_in_plain_json(body)
    return False


@dataclass(frozen = True)
class ChatTemplateRenderResult:
    prompt: str
    reasoning_channel_markers: Optional[tuple[str, ...]] = None
    # The native fallback can drop a tool the active profile kept.
    advertised_tools: Optional[list] = None


def _atem_header_can_extend(tail: str) -> bool:
    for prefix in _ATEM_HEADER_PREFIXES:
        if prefix.startswith(tail):
            return True
        if tail.startswith(prefix):
            rest = tail[len(prefix) :]
            if _ATEM_PARTIAL_TAIL_RE.fullmatch(rest):
                return True
    return False


def _split_partial_atem_header(text: str) -> tuple[str, str]:
    for start in range(max(0, len(text) - _ATEM_HEADER_MAX_LEN), len(text)):
        if _atem_header_can_extend(text[start:]):
            return text[:start], text[start:]
    return text, ""


def _split_partial_marker(text: str, marker: str) -> tuple[str, str]:
    for length in range(min(len(text), len(marker) - 1), 0, -1):
        if text.endswith(marker[:length]):
            return text[:-length], text[-length:]
    return text, ""


def _find_atem_block_end(text: str, start: int = 0) -> tuple[int, int]:
    index, length = -1, 0
    for marker in _ATEM_BLOCK_ENDS:
        found = text.find(marker, start)
        if found >= 0 and (index < 0 or found < index):
            index, length = found, len(marker)
    return index, length


def _atem_partial_framing_len(text: str) -> int:
    """Only unfinished framing is cut; prose such as "...auto=true" stays."""
    for size in range(min(len(text), _ATEM_HEADER_MAX_LEN), 0, -1):
        tail = text[-size:]
        if not (tail.startswith("<") or (tail.startswith("to=") and "<|" in tail)):
            continue
        if any(marker.startswith(tail) for marker in _ATEM_BLOCK_ENDS):
            return size
        if _atem_header_can_extend(tail):
            return size
    return 0


def _split_partial_atem_boundary(text: str) -> tuple[str, str]:
    stable, held = _split_partial_atem_header(text)
    candidate, tail = _split_partial_atem_block_end(text)
    return (candidate, tail) if len(tail) > len(held) else (stable, held)


def _split_partial_atem_block_end(text: str) -> tuple[str, str]:
    stable, held = text, ""
    for marker in _ATEM_BLOCK_ENDS:
        candidate, tail = _split_partial_marker(text, marker)
        if len(tail) > len(held):
            stable, held = candidate, tail
    return stable, held


def _atem_parameter_value(raw: str):
    """NaN and infinities (not allowed by RFC 8259 s6) stay text, as does 1e400, which parses to inf."""
    try:
        value = json.loads(raw)
        json.dumps(value, allow_nan = False)
    except (ValueError, RecursionError):
        return raw
    return value


def _atem_unfinished_tag(text: str) -> int:
    """Only the last tag can be unfinished; "<atem:invoker" is prose, not a tag."""
    starts = [match.start() for match in _ATEM_TAG_START_RE.finditer(text)]
    if not starts:
        return -1
    start = starts[-1]
    fragment = text[start:]
    if ">" in fragment:
        return -1
    for tag in _ATEM_TAGS:
        if tag.startswith(fragment):
            return start
        if fragment.startswith(tag) and fragment[len(tag) : len(tag) + 1] not in _ATEM_NAME_CHARS:
            return start
    return -1


def _atem_surrounding_text(segment: str, *, complete: bool = True) -> str:
    for tag in _ATEM_CALLS_ENVELOPE:
        segment = segment.replace(tag, "")
    if not complete:
        unfinished = _atem_unfinished_tag(segment)
        if unfinished >= 0:
            segment = segment[:unfinished]
    return segment if segment.strip() else ""


def _atem_block_pieces(block: str, *, complete: bool) -> Optional[list[tuple[bool, str]]]:
    """None means no call syntax; unparsed calls would be shown as prose, not executed."""
    pieces: list[tuple[bool, str]] = []
    cursor = 0
    saw_call = False
    for opening in _ATEM_INVOKE_OPEN_RE.finditer(block):
        if opening.start() < cursor:
            continue
        saw_call = True
        pieces.append((False, _atem_surrounding_text(block[cursor : opening.start()])))
        end = block.find(_ATEM_INVOKE_CLOSE, opening.end())
        if end < 0:
            return pieces
        body = block[opening.end() : end]
        parameters = list(_ATEM_PARAMETER_RE.finditer(body))
        if len(parameters) != body.count("<atem:parameter") or "<atem:invoke" in body:
            # Unclosed or stolen closer would run a tool the model did not specify.
            pieces.append((False, block[opening.start() : end + len(_ATEM_INVOKE_CLOSE)]))
            cursor = end + len(_ATEM_INVOKE_CLOSE)
            continue
        arguments = {
            parameter.group("key"): _atem_parameter_value(parameter.group("value"))
            for parameter in parameters
        }
        pieces.append(
            (
                True,
                "<tool_call>"
                + json.dumps({"name": opening.group("name"), "arguments": arguments})
                + "</tool_call>",
            )
        )
        cursor = end + len(_ATEM_INVOKE_CLOSE)
    if not saw_call:
        return None
    pieces.append((False, _atem_surrounding_text(block[cursor:], complete = complete)))
    return pieces


class ReasoningChannelNormalizer:
    """Consumes only its two markers; tool-call and control markers stay for later parsers."""

    def __init__(
        self,
        opening_marker: str,
        closing_marker: str,
        *,
        in_reasoning: bool = False,
    ):
        self._opening_marker = opening_marker
        self._closing_marker = closing_marker
        self._buffer = ""
        self._in_reasoning = in_reasoning
        self._reasoning_done = False
        # Only a generated opener's newline is protocol; after a prompt opener it is content.
        self._skip_opening_newline = False
        # A prompt-supplied opener never streams, so <think> is owed to the first delta with text.
        self._pending_open = in_reasoning

    def feed(self, text: str) -> str:
        self._buffer += text or ""
        output: list[str] = []
        if self._pending_open and self._buffer:
            output.append(_THINK_OPEN)
            self._pending_open = False
        while self._buffer:
            if self._reasoning_done:
                output.append(self._buffer)
                self._buffer = ""
                break

            if self._in_reasoning and self._skip_opening_newline:
                if self._buffer.startswith("\n"):
                    self._buffer = self._buffer[1:]
                self._skip_opening_newline = False
                if not self._buffer:
                    break

            marker = self._closing_marker if self._in_reasoning else self._opening_marker
            index = self._buffer.find(marker)
            if index < 0:
                stable, self._buffer = _split_partial_marker(self._buffer, marker)
                output.append(stable)
                break

            output.append(self._buffer[:index])
            self._buffer = self._buffer[index + len(marker) :]
            if self._in_reasoning:
                output.append(_THINK_CLOSE)
                self._in_reasoning = False
                self._reasoning_done = True
            else:
                output.append(_THINK_OPEN)
                self._in_reasoning = True
                self._skip_opening_newline = True
        return "".join(output)

    def finish(self) -> str:
        output = self.drain()
        if self._in_reasoning:
            # Nothing generated: emit no block, not a close with no opener.
            if not self._pending_open:
                output += _THINK_CLOSE
            self._pending_open = False
            self._in_reasoning = False
            self._reasoning_done = True
        return output

    def drain(self) -> str:
        output = self._buffer
        self._buffer = ""
        return output


class InklingMessageNormalizer:
    """Inkling 2: only the first thought becomes <think>; tool calls keep opener and closer for the parser."""

    def __init__(
        self,
        *_markers,
        in_reasoning: bool = False,
        continued: bool = False,
    ):
        self._buffer = ""
        self._state = "thought" if in_reasoning else "text" if continued else "header"
        self._thought_seen = in_reasoning
        self._think_open = False
        self._in_string = False
        self._escape = False
        # [at, len] of each <think>: opener's offset in the output, then body length.
        self.thought_spans: list[list[int]] = []
        self._emitted = 0

    def feed(self, text: str) -> str:
        self._buffer += text or ""
        return self._consume(final = False)

    def drain(self) -> str:
        return self._consume(final = True)

    def finish(self) -> str:
        output = self.drain()
        if self._think_open:
            output += _THINK_CLOSE
            self._emitted += len(_THINK_CLOSE)
            self._think_open = False
        return output

    def _consume(self, final: bool) -> str:
        output: list[str] = []
        while self._buffer:
            if self._state == "header":
                found = [
                    (self._buffer.find(opener), opener)
                    for opener in _INKLING_CONTENT_OPENS
                    if opener in self._buffer
                ]
                if not found:
                    if not final and len(self._buffer) <= _INKLING_HEADER_MAX_LEN:
                        break
                    self._state = "text"
                    continue
                index, opener = min(found)
                self._buffer = self._buffer[index + len(opener) :]
                if opener == _INKLING_TOOL_CALL_OPEN:
                    output.append(opener)
                    self._state, self._in_string, self._escape = "tool", False, False
                elif opener == _INKLING_THOUGHT_OPEN and not self._thought_seen:
                    self._state, self._thought_seen = "thought", True
                else:
                    self._state = "text"
            elif self._state == "tool":
                index = self._tool_call_end()
                if index < 0:
                    held = (
                        ""
                        if final or self._in_string
                        else _split_partial_marker(self._buffer, _INKLING_MESSAGE_END)[1]
                    )
                    output.append(self._buffer[: len(self._buffer) - len(held)])
                    self._buffer = held
                    break
                index += len(_INKLING_MESSAGE_END)
                output.append(self._buffer[:index])
                self._buffer = self._buffer[index:]
                self._state = "header"
            else:
                found = [
                    (self._buffer.find(marker), marker)
                    for marker in _INKLING_BODY_ENDS
                    if marker in self._buffer
                ]
                if not found:
                    held = (
                        ""
                        if final
                        else max(
                            (
                                _split_partial_marker(self._buffer, marker)[1]
                                for marker in _INKLING_BODY_ENDS
                            ),
                            key = len,
                        )
                    )
                    output.append(self._body(self._buffer[: len(self._buffer) - len(held)], output))
                    self._buffer = held
                    break
                index, marker = min(found)
                output.append(self._body(self._buffer[:index], output))
                self._buffer = self._buffer[index + len(marker) :]
                if self._think_open:
                    output.append(_THINK_CLOSE)
                    self._think_open = False
                self._state = "header"
        result = "".join(output)
        self._emitted += len(result)
        return result

    def _body(self, text: str, output: list) -> str:
        if self._state != "thought" or not text:
            return text
        if self._think_open:
            self.thought_spans[-1][1] += len(text)
            return text
        self._think_open = True
        self.thought_spans.append([self._emitted + sum(map(len, output)), len(text)])
        return _THINK_OPEN + text

    def _tool_call_end(self) -> int:
        for index, char in enumerate(self._buffer):
            if self._escape:
                self._escape = False
            elif self._in_string:
                if char == "\\":
                    self._escape = True
                elif char == '"':
                    self._in_string = False
            elif char == '"':
                self._in_string = True
            elif self._buffer.startswith(_INKLING_MESSAGE_END, index):
                return index
        return -1


class RecipientChannelNormalizer:
    """Muse Glimmer: blocks name a recipient; generation resumes after "<|start|>assistant"."""

    def __init__(
        self,
        reasoning_recipient: str = "self",
        reply_recipient: str = "user",
        *,
        guided: bool = False,
    ):
        self._guided = guided
        self._reasoning_recipient = reasoning_recipient
        self._reply_recipient = reply_recipient
        self._buffer = ""
        self._in_reasoning = False
        self._in_reply = False
        self._tool_header = None
        self._passthrough = False
        self._skip_opening_newline = False
        self._between_blocks = True
        self._tool_scanned = 0

    def feed(self, text: str) -> str:
        self._buffer += text or ""
        output: list[str] = []
        while self._buffer:
            if self._passthrough:
                output.append(self._buffer)
                self._buffer = ""
                break

            if self._tool_header is not None:
                index, length = _find_atem_block_end(self._buffer, self._tool_scanned)
                if index < 0:
                    # Everything but a possible split terminator has been ruled out.
                    self._tool_scanned = max(0, len(self._buffer) - _ATEM_BLOCK_END_MAX_LEN + 1)
                    break
                block = self._buffer[:index]
                self._buffer = self._buffer[index + length :]
                self._tool_header = None
                self._tool_scanned = 0
                pieces = _atem_block_pieces(block, complete = True)
                self._between_blocks = True
                if pieces is not None:
                    output.append("".join(text for _, text in pieces))
                    continue
                # A block with no call keeps its body; the turn is still normalized after it.
                output.append(_atem_surrounding_text(block))
                continue

            if self._in_reply:
                index, length = _find_atem_block_end(self._buffer)
                if index < 0:
                    stable, self._buffer = _split_partial_atem_block_end(self._buffer)
                    output.append(stable)
                    break
                output.append(self._buffer[:index])
                self._buffer = self._buffer[index + length :]
                self._in_reply = False
                self._between_blocks = True
                continue

            if self._in_reasoning:
                if self._skip_opening_newline:
                    if self._buffer == "\r":
                        break  # cannot tell "\r " from a lone "\r" yet
                    for newline in ("\r\n", "\n"):
                        if self._buffer.startswith(newline):
                            self._buffer = self._buffer[len(newline) :]
                            break
                    self._skip_opening_newline = False
                    if not self._buffer:
                        break
                index, length = _find_atem_block_end(self._buffer)
                if index < 0:
                    stable, self._buffer = _split_partial_atem_block_end(self._buffer)
                    output.append(stable)
                    break
                output.append(self._buffer[:index])
                self._buffer = self._buffer[index + length :]
                output.append(_THINK_CLOSE)
                self._in_reasoning = False
                self._between_blocks = True
                continue

            # Strip framing whitespace only if nothing was emitted since the last block, so chunking is safe.
            if self._between_blocks:
                stripped = self._buffer.lstrip()
                if stripped != self._buffer:
                    self._buffer = stripped
                    if not self._buffer:
                        break

            match = _ATEM_HEADER_RE.search(self._buffer)
            block_end, end_len = _find_atem_block_end(self._buffer)
            if block_end >= 0 and (match is None or block_end < match.start()):
                # A terminator with no open block is framing; continue_final_message resumes inside a block.
                output.append(self._buffer[:block_end])
                self._buffer = self._buffer[block_end + end_len :]
                self._between_blocks = True
                continue
            if match is None:
                stable, self._buffer = _split_partial_atem_boundary(self._buffer)
                output.append(stable)
                self._between_blocks = self._between_blocks and not stable
                break

            recipient = match.group("recipient")
            preface = self._buffer[: match.start()]
            self._between_blocks = self._between_blocks and not preface
            if recipient == self._reasoning_recipient:
                output.append(self._buffer[: match.start()])
                self._buffer = self._buffer[match.end() :]
                output.append(_THINK_OPEN)
                self._in_reasoning = True
                self._skip_opening_newline = True
            elif recipient == self._reply_recipient:
                output.append(self._buffer[: match.start()])
                self._buffer = self._buffer[match.end() :]
                self._in_reply = True
                self._passthrough = self._guided
            else:
                output.append(self._buffer[: match.start()])
                self._tool_header = self._buffer[match.start() : match.end()]
                self._buffer = self._buffer[match.end() :]
        return "".join(output)

    def finish(self) -> str:
        output = self._flush(keep_calls = True)
        if self._in_reasoning:
            output += _THINK_CLOSE
            self._in_reasoning = False
        return output

    def drain(self) -> str:
        """A held-back tool call is dropped, never run."""
        return self._flush(keep_calls = False)

    def _flush(self, *, keep_calls: bool) -> str:
        output = self._buffer
        self._buffer = ""
        if self._tool_header is not None:
            pieces = _atem_block_pieces(output, complete = False)
            if pieces is None:
                output = _atem_surrounding_text(output, complete = False)
            else:
                output = "".join(t for is_call, t in pieces if keep_calls or not is_call)
            self._tool_header = None
        elif output:
            # Held as possible framing; the stream ended, so drop it rather than show markup.
            held = _atem_partial_framing_len(output)
            output = output[: len(output) - held] if held else output
        if not self._in_reasoning:
            # Text before a later delta is already emitted, so it must not be re-parsed as a header.
            self._passthrough = True
        return output


class ThoughtSpans(str):
    """Carries thought_spans, so a literal <think> in the text is never read as one."""

    thought_spans: tuple = ()


def with_thought_spans(
    text: str,
    normalizer,
    prefix: str = "",
) -> str:
    # A prefilled prefix is text no span covers, so that snapshot keeps tag parsing.
    spans = getattr(normalizer, "thought_spans", None)
    if spans is None or prefix:
        return text
    snapshot = ThoughtSpans(text)
    snapshot.thought_spans = tuple(map(tuple, spans))
    return snapshot


def make_reasoning_normalizer(
    markers: tuple[str, ...],
    *,
    in_reasoning: bool = False,
    continued: bool = False,
    guided: bool = False,
):
    if markers and markers[0] == _ATEM_REASONING_RECIPIENT:
        return RecipientChannelNormalizer(*markers, guided = guided)
    if tuple(markers) == (_INKLING_THOUGHT_OPEN, _INKLING_MESSAGE_END):
        return InklingMessageNormalizer(*markers, in_reasoning = in_reasoning, continued = continued)
    return ReasoningChannelNormalizer(*markers, in_reasoning = in_reasoning)


def prompt_opens_reasoning_channel(
    prompt: Optional[str],
    markers: Optional[tuple[str, str]],
    continued: bool = False,
) -> bool:
    """Only the tail counts, as history can hold the opener."""
    if continued or not prompt or not markers:
        return False
    opening_marker = markers[0]
    opened_at = prompt.rfind(opening_marker)
    if opened_at < 0:
        return False
    return not prompt[opened_at + len(opening_marker) :].strip()


def normalize_reasoning_snapshots(
    stream,
    tokenizer = None,
    cancel_event = None,
    markers: Optional[tuple[str, ...]] = None,
    tools = None,
    prompt: Optional[str] = None,
    continued: bool = False,
    ended = None,
    prefix: str = "",
    guided: bool = False,
):
    markers = markers or detect_reasoning_channel_markers(tokenizer, tools = tools)
    if markers is None:
        yield from stream
        return

    normalizer = make_reasoning_normalizer(
        markers,
        in_reasoning = prompt_opens_reasoning_channel(prompt, markers, continued),
        continued = continued,
        guided = guided,
    )
    raw_output = ""
    normalized_output = ""
    for snapshot in stream:
        if not snapshot.startswith(raw_output):
            raise RuntimeError("Reasoning normalization requires cumulative text snapshots")
        delta = normalizer.feed(snapshot[len(raw_output) :])
        raw_output = snapshot
        if delta:
            normalized_output += delta
            yield with_thought_spans(normalized_output, normalizer, prefix)

    cancelled = (
        not (ended is not None and ended()) and cancel_event is not None and cancel_event.is_set()
    )
    tail = normalizer.drain() if cancelled else normalizer.finish()
    if tail:
        normalized_output += tail
        yield with_thought_spans(normalized_output, normalizer, prefix)


def detect_think_prefill(
    prompt: Optional[str],
    special_tokens = None,
    *,
    preserves_think_close: bool = False,
    resumes_thought: bool = False,
) -> str:
    """Returns "" if </think> is special and stripped, unless preserves_think_close keeps it."""
    if not prompt:
        return ""
    open_idx = prompt.rfind(_THINK_OPEN)
    if open_idx == -1:
        return ""
    tail = prompt[open_idx:]
    if _THINK_CLOSE in tail or (tail.strip() != _THINK_OPEN and not resumes_thought):
        return ""
    if not preserves_think_close and special_tokens and _THINK_CLOSE in set(special_tokens):
        return ""
    return _THINK_OPEN if resumes_thought else tail


def _normalize_tool_call_arguments(messages: list) -> list:
    """Strict templates call .items() on tool arguments, so JSON strings must become dicts."""
    mutated = False
    out: list = []
    for msg in messages:
        tool_calls = msg.get("tool_calls") if isinstance(msg, dict) else None
        if not tool_calls:
            out.append(msg)
            continue
        new_calls = []
        msg_changed = False
        for call in tool_calls:
            fn = call.get("function") if isinstance(call, dict) else None
            args = fn.get("arguments") if isinstance(fn, dict) else None
            if isinstance(args, str):
                try:
                    parsed = json.loads(args)
                except (ValueError, TypeError, RecursionError):
                    parsed = None
                if isinstance(parsed, dict):
                    call = {**call, "function": {**fn, "arguments": parsed}}
                    msg_changed = True
            new_calls.append(call)
        if msg_changed:
            out.append({**msg, "tool_calls": new_calls})
            mutated = True
        else:
            out.append(msg)
    return out if mutated else messages


def _take_tool_result(pending: list, call_id) -> Optional[dict]:
    if call_id:
        for i, result in enumerate(pending):
            if result.get("tool_call_id") == call_id:
                return pending.pop(i)
    for i, result in enumerate(pending):
        if not result.get("tool_call_id"):
            return pending.pop(i)
    return None


def _split_parallel_tool_calls(messages: list) -> list:
    """Llama 3.x templates render only one tool call per message."""
    if not any(isinstance(m, dict) and len(m.get("tool_calls") or ()) > 1 for m in messages):
        return messages

    out: list = []
    i = 0
    total = len(messages)
    while i < total:
        msg = messages[i]
        calls = msg.get("tool_calls") if isinstance(msg, dict) else None
        if not calls or len(calls) <= 1:
            out.append(msg)
            i += 1
            continue

        j = i + 1
        pending: list = []
        while (
            j < total
            and isinstance(messages[j], dict)
            and messages[j].get("role") in ("tool", "ipython")
        ):
            pending.append(messages[j])
            j += 1

        for idx, call in enumerate(calls):
            piece = {**msg, "tool_calls": [call]}
            if idx:
                piece["content"] = ""
            out.append(piece)
            result = _take_tool_result(pending, call.get("id") if isinstance(call, dict) else None)
            if result is not None:
                out.append(result)
        out.extend(pending)
        i = j
    return out


def _repair_orphan_tool_results(messages: list) -> list:
    """Adds placeholder calls for orphan tool results. Fallback only, as the model reads them."""
    mutated = False
    out: list = []
    linked = False
    repaired_at = None

    for message in messages:
        role = message.get("role") if isinstance(message, dict) else None
        if role != "tool":
            linked = role == "assistant" and bool(message.get("tool_calls"))
            repaired_at = None
            out.append(message)
            continue
        if linked and repaired_at is None:
            out.append(message)
            continue

        call_id = message.get("tool_call_id") or f"replayed_tool_{len(out)}"
        call = {
            "id": call_id,
            "type": "function",
            "function": {"name": message.get("name") or "tool", "arguments": {}},
        }
        if repaired_at is not None:
            calls = out[repaired_at]["tool_calls"]
            if all(c.get("id") != call_id for c in calls):
                out[repaired_at] = {**out[repaired_at], "tool_calls": [*calls, call]}
        elif out and isinstance(out[-1], dict) and out[-1].get("role") == "assistant":
            out[-1] = {**out[-1], "tool_calls": [call]}
            repaired_at = len(out) - 1
        else:
            out.append({"role": "assistant", "content": "", "tool_calls": [call]})
            repaired_at = len(out) - 1
        if not message.get("tool_call_id"):
            message = {**message, "tool_call_id": call_id}
        out.append(message)
        linked = True
        mutated = True

    return out if mutated else messages


_MARKUP_BY_TOKENIZER: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


def _special_token_strings(tokenizer) -> dict:
    specials: dict = {}
    for name in _SPECIAL_TOKEN_VARIABLES:
        try:
            value = getattr(tokenizer, name, None)
        except Exception:
            # Raising properties on a partly loaded model must never fail the request.
            continue
        if value is not None and not isinstance(value, str):
            value = getattr(value, "content", None)
        if isinstance(value, str) and value:
            specials[name] = value
    return specials


_NATIVE_MARKUP_BY_TOKENIZER: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


def _template_key(template):
    if isinstance(template, str):
        return template
    try:
        return json.dumps(template, sort_keys = True, default = str)
    except (TypeError, ValueError):
        return repr(template)


def _cached_markup(store, tokenizer, key, build):
    try:
        entry = store.get(tokenizer)
    except TypeError:
        entry = None
    if isinstance(entry, dict):
        hit = entry.get(key, _UNPARSED)
        if hit is not _UNPARSED:
            return hit
    profile = build()
    try:
        entry = entry if isinstance(entry, dict) else {}
        if len(entry) >= 4:
            entry.clear()
        entry[key] = profile
        store[tokenizer] = entry
    except TypeError:
        pass
    return profile


def _vocabulary_size_key(inner):
    # Not len(): on a fast tokenizer it builds the whole vocabulary map.
    try:
        return (inner.vocab_size, len(getattr(inner, "added_tokens_decoder", None) or ()))
    except Exception:
        return None


def _native_markup_for_tokenizer(tokenizer, native_tpl, tools) -> Optional[ModelMarkup]:
    inner = getattr(tokenizer, "tokenizer", tokenizer)
    specials = _special_token_strings(inner)
    key = (
        _template_key(native_tpl),
        bool(tools),
        _vocabulary_size_key(inner),
        tuple(sorted(specials.items())),
    )
    return _cached_markup(
        _NATIVE_MARKUP_BY_TOKENIZER,
        tokenizer,
        key,
        lambda: model_markup(native_tpl, _vocabulary_of(tokenizer), tools, specials = specials),
    )


def markup_for_tokenizer(
    tokenizer,
    tools = None,
    template = None,
) -> Optional[ModelMarkup]:
    """None when unreadable, so curated patterns apply."""
    if tokenizer is None:
        return None
    # Vision models: chat_template on the processor, vocabulary on the inner tokenizer.
    inner = getattr(tokenizer, "tokenizer", tokenizer)
    # An explicit template is what this request renders with (#7066).
    if not template:
        template = getattr(tokenizer, "chat_template", None)
    if not template:
        template = getattr(inner, "chat_template", None)
    is_processor = _is_processor(tokenizer)
    # A processor always renders default, so tools do not change its profile or cache key.
    selector = bool(tools) and not is_processor
    # ProcessorMixin does NOT switch to "tool_use" implicitly (#7066).
    return _cached_markup(
        _MARKUP_BY_TOKENIZER,
        tokenizer,
        (_template_key(template), selector),
        lambda: model_markup(
            template,
            _tokenizer_strings(inner),
            tools,
            prefer_tool_use = not is_processor,
            specials = _special_token_strings(inner),
        ),
    )


def trailing_assistant_text(messages: list) -> Optional[str]:
    if not messages:
        return None
    last = messages[-1]
    if not isinstance(last, dict) or last.get("role") != "assistant":
        return None
    if last.get("tool_calls"):
        return None
    content = last.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        texts = []
        for part in content:
            if not isinstance(part, dict) or part.get("type") != "text":
                return None
            texts.append(str(part.get("text") or ""))
        return "".join(texts)
    return None


def trailing_assistant_resume_kind(messages: list) -> Optional[str]:
    text = trailing_assistant_text(messages)
    if text:
        return "content"
    if text is None:
        return None
    reasoning = messages[-1].get("reasoning_content")
    if isinstance(reasoning, str) and reasoning.strip():
        return "reasoning_content"
    return None


def last_user_text(messages: list) -> str:
    """An empty newest user turn counts, so an older question is never resurrected."""
    from core.inference.message_content import content_to_text

    for message in reversed(messages or []):
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        return re.sub(r"<img[^>]*>", "", content_to_text(message.get("content"))).strip()
    return ""


_STRUCTURED_IMAGE_TYPES = ("image", "image_url", "input_image")
_STRUCTURED_VIDEO_TYPES = ("video", "video_url", "input_video")
_STRUCTURED_AUDIO_TYPES = ("audio",)


def _count_structured_parts(content, types) -> int:
    if isinstance(content, list):
        return sum(_count_structured_parts(item, types) for item in content)
    if not isinstance(content, dict):
        return 0
    if str(content.get("type", "")).lower() in types:
        return 1
    return _count_structured_parts(content.get("content"), types)


def count_structured_images(content) -> int:
    return _count_structured_parts(content, _STRUCTURED_IMAGE_TYPES)


def flatten_part_lists(
    messages: list,
    image_marker: Optional[str] = None,
    audio_marker: Optional[str] = None,
) -> Optional[list]:
    def typed(text):
        # The template never names the marker, so typed ones survive the sweep; break them up.
        if image_marker and isinstance(text, str):
            return text.replace(image_marker, f"{image_marker[0]} {image_marker[1:]}")
        return text

    flattened, changed = [], False
    for message in messages:
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, list):
            flattened.append(
                {**message, "content": typed(content)} if isinstance(content, str) else message
            )
            continue
        pieces = []
        for part in content:
            if isinstance(part, str):
                text = typed(part)
            elif not isinstance(part, dict):
                return None
            elif part.get("type") == "text":
                text = typed(part.get("text"))
            elif str(part.get("type", "")).lower() in _STRUCTURED_IMAGE_TYPES and image_marker:
                text = image_marker
            elif str(part.get("type", "")).lower() in _STRUCTURED_AUDIO_TYPES and audio_marker:
                text = audio_marker
            else:
                return None
            if isinstance(text, str) and text:
                pieces.append(text)
        flattened.append({**message, "content": "\n".join(pieces)})
        changed = True
    return flattened if changed else None


def count_structured_videos(content) -> int:
    return _count_structured_parts(content, _STRUCTURED_VIDEO_TYPES)


def count_structured_audios(content) -> int:
    return _count_structured_parts(content, _STRUCTURED_AUDIO_TYPES)


def structured_media_reprs(content) -> set:
    media_types = _STRUCTURED_IMAGE_TYPES + _STRUCTURED_VIDEO_TYPES + _STRUCTURED_AUDIO_TYPES
    if isinstance(content, list):
        values = (
            {str(content), json.dumps(content, ensure_ascii = False)}
            if _count_structured_parts(content, media_types)
            else set()
        )
        for item in content:
            values.update(structured_media_reprs(item))
        return values
    if not isinstance(content, dict):
        return set()
    if str(content.get("type", "")).lower() in media_types:
        return {str(content), json.dumps(content, ensure_ascii = False)}
    return structured_media_reprs(content.get("content"))


def prompt_serializes_structured_media(prompt, messages) -> bool:
    from core.inference.message_content import content_to_text

    media_reprs = set()
    for message in messages:
        if isinstance(message, dict):
            media_reprs.update(structured_media_reprs(message.get("content")))
    text_content = [
        content_to_text(message.get("content")) for message in messages if isinstance(message, dict)
    ]
    return any(
        prompt.count(media_repr) > sum(content.count(media_repr) for content in text_content)
        for media_repr in media_reprs
    )


def vlm_prompt_issue(prompt, messages) -> Optional[str]:
    if not isinstance(prompt, str) or not prompt.strip():
        return "an empty prompt"
    if prompt_serializes_structured_media(prompt, messages):
        return "serialized structured image content"
    return None


def messages_have_tool_history(messages) -> bool:
    return any(
        isinstance(message, dict)
        and (
            message.get("role") == "tool"
            or message.get("tool_calls")
            or message.get("tool_call_id")
        )
        for message in messages
    )


def alternating_turns(messages: list, keep_reasoning: bool = False) -> list:
    """Ends on the newest user turn; of same-role neighbors the later is kept."""
    from core.inference.message_content import content_to_text, named_turn

    messages = list(messages or [])
    newest = max(
        (i for i, m in enumerate(messages) if isinstance(m, dict) and m.get("role") == "user"),
        default = -1,
    )
    turns = []
    for index, message in enumerate(messages[: newest + 1]):
        turn = message
        if index != newest:
            if not isinstance(message, dict) or message.get("role") not in ("user", "assistant"):
                continue
            text = content_to_text(message.get("content")).strip()
            reasoning = (
                message.get("reasoning_content")
                if keep_reasoning and message["role"] == "assistant"
                else None
            )
            # Empty user turns stay; a cut-off thought is kept only between two user turns.
            if (
                not text
                and message["role"] == "assistant"
                and not (reasoning and turns and turns[-1]["role"] == "user")
            ):
                continue
            turn = named_turn({"role": message["role"], "content": text}, message)
            if reasoning:
                turn["reasoning_content"] = reasoning
        if turns and turns[-1]["role"] == turn["role"]:
            turns[-1] = turn
        elif turns or turn["role"] == "user":
            turns.append(turn)
    return turns


def merge_user_content(
    a: Any,
    b: Any,
    *,
    join_text_seam: bool = False,
) -> Any:
    if isinstance(a, str) and isinstance(b, str):
        if not a:
            return b
        if not b:
            return a
        return a + "\n\n" + b

    def _parts(c: Any) -> list:
        if c is None:
            return []
        if isinstance(c, str):
            return [{"type": "text", "text": c}] if c else []
        if isinstance(c, list):
            return list(c)
        return [{"type": "text", "text": str(c)}]

    def _prose(part: Any) -> Any:
        from core.inference.mcp_images import _is_image_turn_note
        text = part.get("text") if isinstance(part, dict) and part.get("type") == "text" else None
        # A tool picture's note stays its own part: image trimming finds it by its prefix.
        return (
            text
            if isinstance(text, str) and text.strip() and not _is_image_turn_note(text)
            else None
        )

    head, tail = _parts(a), _parts(b)
    if join_text_seam and head and tail and _prose(head[-1]) and _prose(tail[0]):
        # Templates concatenate text parts bare, which would glue the two turns' words together.
        seam = {**head[-1], "text": _prose(head[-1]) + "\n\n" + _prose(tail[0])}
        return [*head[:-1], seam, *tail[1:]]
    return head + tail


def coalesce_consecutive_user_turns(
    messages: list[dict], *, join_text_seam: bool = False
) -> list[dict]:
    out: list[dict] = []
    for m in messages:
        if m.get("role") == "user" and out and out[-1].get("role") == "user":
            prev = dict(out[-1])
            prev["content"] = merge_user_content(
                prev.get("content"), m.get("content"), join_text_seam = join_text_seam
            )
            if prev.get("name") != m.get("name"):
                prev.pop("name", None)
            out[-1] = prev
            continue
        out.append(m)
    return out


def _with_joined_replies(messages: list, into_calls: bool = True) -> list:
    """Without into_calls, an empty question parts a reply from calls."""
    out: list = []
    for message in messages:
        assistant = message.get("role") == "assistant"
        last = out[-1] if out else {}
        in_a_row = assistant and last.get("role") == "assistant" and not last.get("tool_calls")
        parted = in_a_row and not into_calls and last.get("content") and message.get("tool_calls")
        if in_a_row and not parted:
            joined = {**last, **message}
            if not joined.get("tool_calls"):
                joined.pop("tool_calls", None)
            before, after = last.get("content"), message.get("content")
            joined["content"] = (
                merge_user_content(before, after, join_text_seam = True)
                if before and after
                else before or after or ""
            )
            thoughts = [
                m["reasoning_content"] for m in (last, message) if m.get("reasoning_content")
            ]
            if thoughts:
                joined["reasoning_content"] = "\n\n".join(thoughts)
            if last.get("name") != message.get("name"):
                joined.pop("name", None)
            out[-1] = joined
            continue
        if parted or assistant and all(m.get("role") in ("system", "developer") for m in out):
            out.append({"role": "user", "content": ""})
        out.append(message)
    return out


def _with_parted_users(messages: list) -> list:
    out: list = []
    for message in messages:
        if message.get("role") == "user" and out and out[-1].get("role") == "tool":
            out.append({"role": "assistant", "content": "I have the result."})
        out.append(message)
    return coalesce_consecutive_user_turns(out, join_text_seam = True)


@functools.lru_cache(maxsize = 256)
def _template_takes(template: str, turns: tuple) -> Optional[bool]:
    """None if refused, else whether the template shows the text beside every call."""
    for parts, arguments in ((False, {}), (False, "{}"), (True, {})):
        call = {
            "id": "probecall",
            "type": "function",
            "function": {"name": "probe", "arguments": arguments},
        }
        messages = []
        for i, (role, calls) in enumerate(turns):
            text = f"turn {i}."
            message = {"role": role, "content": [{"type": "text", "text": text}] if parts else text}
            if calls is not None:
                message["tool_calls"] = [call] * calls
            elif role == "tool":
                message.update(tool_call_id = "probecall", name = "probe")
            messages.append(message)
        try:
            prompt = compile_runtime_chat_template(template, trim_blocks = True).render(
                messages = messages, bos_token = "", eos_token = "", add_generation_prompt = True
            )
        except Exception:
            continue
        return all(f"turn {i}." in prompt for i, (_role, calls) in enumerate(turns) if calls)
    return None


_BEFORE_A_USER_TURN = {
    ("tool", "user"): (("user", None), ("assistant", 1), ("tool", None), ("user", None)),
    ("user", "user"): (("user", None), ("user", None)),
}


def turns_the_template_takes(messages: list, template: Optional[str]) -> list:
    from core.inference.mcp_images import prepare_image_turn_boundaries
    from utils.current_date_prompt_settings import date_as_own_turns

    messages = date_as_own_turns(prepare_image_turn_boundaries(messages, template), template)
    if not isinstance(template, str) or not all(isinstance(m, dict) for m in messages):
        return messages
    joined = _with_joined_replies(messages)
    refused = any(
        _template_takes(template, turns) is None
        for pair, turns in _BEFORE_A_USER_TURN.items()
        if pair in {(a.get("role"), b.get("role")) for a, b in zip(messages, messages[1:])}
    )
    if not refused and len(joined) == len(messages) and all(map(operator.is_, joined, messages)):
        return messages

    def takes(chat):
        # An empty call list is not a missing one: some templates only test presence.
        calls = (m.get("tool_calls") for m in chat)
        return _template_takes(
            template,
            tuple(
                (m.get("role"), None if c is None else int(bool(c))) for m, c in zip(chat, calls)
            ),
        )

    if takes(messages) is not None:
        return messages
    parted = _with_joined_replies(messages, into_calls = False)
    for whole, split in ((joined, parted), map(_with_parted_users, (joined, parted))):
        if takes(whole):
            return whole
        chat = next((chat for chat in (split, whole) if takes(chat) is not None), None)
        if chat is not None:
            return chat
    return messages


def messages_with_attached_image(
    messages: list,
    system_prompt: str = "",
    fallback_user_text: str = "",
    structured_content: bool = False,
    image: int = 1,
    video: int = 0,
    audio: Any = None,
    extra_audio: Sequence[Any] = (),
) -> list:
    conversation = list(messages or [])
    if structured_content:
        # EVERY message: a processor template raises on a replayed turn left as a string.
        def _as_parts(message):
            if not isinstance(message, dict):
                return message
            body = message.get("content")
            if isinstance(body, list):
                return message
            if isinstance(body, str) and body:
                return {**message, "content": [{"type": "text", "text": body}]}
            # exclude_none strips content from an assistant tool-call turn entirely.
            return {**message, "content": []}

        conversation = [_as_parts(m) for m in conversation]
    if system_prompt:
        conversation.insert(
            0,
            {
                "role": "system",
                "content": (
                    [{"type": "text", "text": system_prompt}]
                    if structured_content
                    else system_prompt
                ),
            },
        )
    # Once per medium: a reverse scan would mark a nudge retry's correction, not the question.
    parts = [
        {"type": part_type}
        for part_type, wanted, counter in (
            ("image", image, count_structured_images),
            ("video", video, count_structured_videos),
        )
        if not any(
            isinstance(m, dict) and isinstance(m.get("content"), list) and counter(m["content"])
            for m in conversation
        )
        for _ in range(int(wanted))
    ]
    if audio is not None:
        parts.append({"type": "audio", "audio": audio})
        parts.extend({"type": "audio", "audio": clip} for clip in extra_audio)
    if not parts and not fallback_user_text:
        return conversation
    for index in range(len(conversation) - 1, -1, -1):
        message = conversation[index]
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        content = message.get("content", "")
        if isinstance(content, str):
            text = content if content.strip() else fallback_user_text or content
            content = [{"type": "text", "text": text}]
        elif not isinstance(content, list):
            break
        elif fallback_user_text and not last_user_text([message]):
            content = [*content, {"type": "text", "text": fallback_user_text}]
        conversation[index] = {**message, "content": parts + list(content)}
        return conversation
    if parts and (fallback_user_text or audio is not None):
        conversation.append(
            {"role": "user", "content": parts + [{"type": "text", "text": fallback_user_text}]}
        )
    return conversation


def render_advertising_tools(render, tools):
    """A template can drop the schema without raising; no-tools probe first, so the last render is real."""
    if not tools:
        return render(None), False
    try:
        without_tools = render(None)
    except Exception as exc:
        logger.debug("No-tools probe failed; keeping the tools prompt: %s", exc)
        return render(tools), True
    prompt = render(tools)
    return prompt, prompt != without_tools


def append_assistant_turn(
    conversation: list,
    assistant_msg: dict,
    *,
    continue_final_message: bool = False,
) -> None:
    prev_text = trailing_assistant_text(conversation) if continue_final_message else None
    if prev_text is not None and isinstance(assistant_msg.get("content"), str):
        # Copy: the caller owns assistant_msg.
        merged_msg = {**conversation[-1], **assistant_msg}
        merged_msg["content"] = f"{prev_text}{assistant_msg['content']}"
        added_reasoning = assistant_msg.get("reasoning_content")
        if (
            isinstance(added_reasoning, str)
            and trailing_assistant_resume_kind(conversation) == "reasoning_content"
        ):
            merged_msg["reasoning_content"] = (
                f"{conversation[-1]['reasoning_content']}{added_reasoning}"
            )
        conversation[-1] = merged_msg
        return
    conversation.append(assistant_msg)


def partial_joiner(messages: list, continue_final_message: bool):
    partial = trailing_assistant_text(messages) if continue_final_message else None
    # An indent not a multiple of four may be cut inside: the reply's space completes it.
    if not re.search(r"(?:\S |(?:\A|\n)(?: {4})+)\Z", partial or ""):
        return None

    def join(item):
        row = isinstance(item, tuple)
        text = item[1] if row else item
        if type(text) is str and text[:1] == " " and not text[1:2].isspace():
            item = (item[0], text[1:]) if row else text[1:]
        return item

    return join


def joined_to_partial(stream, messages: list, continue_final_message: bool):
    join = partial_joiner(messages, continue_final_message)
    if join is None:
        yield from stream
        return
    with contextlib.closing(stream):
        for item in stream:
            yield join(item)


def strip_open_reasoning_prefill(prefix: str) -> str:
    """An unclosed prompt-final think opener would make a spliced answer resume as reasoning."""
    open_at = prefix.rfind(_THINK_OPEN)
    if open_at == -1 or open_at < prefix.rfind(_THINK_CLOSE):
        return prefix
    if prefix[open_at + len(_THINK_OPEN) :].strip():
        return prefix
    return prefix[:open_at]


class ThoughtUnresumableError(ValueError):
    public = True
    openai_param = "continue_final_message"

    def __init__(self):
        super().__init__("This model cannot resume a response that stopped mid-thought. Use Retry.")


def template_resumes_thought(tokenizer, tools = None) -> bool:
    if detect_reasoning_channel_markers(tokenizer, tools = tools) is not None:
        return False
    return any(
        _THINK_OPEN in template for template in _selected_chat_template_strings(tokenizer, tools)
    )


def splice_resumed_thought(prefix: str, thought: str) -> str:
    open_at = prefix.rfind(_THINK_OPEN)
    if open_at != -1 and prefix[open_at + len(_THINK_OPEN) :].strip() in ("", _THINK_CLOSE):
        prefix = prefix[:open_at]
    return f"{prefix}{_THINK_OPEN}{thought}"


def _keep_partial_ending(prompt: str, partial: str) -> str:
    """A template that trims turns drops this whitespace, so the reply would write it again."""
    ending = partial[len(partial.rstrip()) :]
    return prompt if not ending or prompt[-1:].isspace() else f"{prompt}{ending}"


def render_prompt_with_boundary(
    processor,
    messages: list,
    continue_final_message: bool = False,
    tools: Optional[list] = None,
) -> str:
    for template in _selected_chat_template_strings(processor, tools):
        messages = turns_the_template_takes(messages, template)
    extra = {"tools": tools} if tools else {}
    partial = trailing_assistant_text(messages) if continue_final_message else None
    if not partial:
        return processor.apply_chat_template(
            messages, add_generation_prompt = True, tokenize = False, **extra
        )
    try:
        prompt = processor.apply_chat_template(
            messages,
            add_generation_prompt = False,
            continue_final_message = True,
            tokenize = False,
            **extra,
        )
        return _keep_partial_ending(prompt, partial)
    except TypeError:
        prefix = processor.apply_chat_template(
            messages[:-1], add_generation_prompt = True, tokenize = False, **extra
        )
        return f"{strip_open_reasoning_prefill(prefix)}{partial}"


def neutralize_for_render(tokenizer, messages: list, tools: Optional[list]):
    """Gated on the loaded model's markers, so another family's sentinel is left alone."""
    markup = markup_for_tokenizer(tokenizer, tools)
    tools = neutralize_tool_descriptions(tools, None, markup)
    # Sanitizing can empty the catalog and flip the selector, so re-profile first.
    if bool(tools) != bool(markup and getattr(markup, "selected_with_tools", False)):
        markup = markup_for_tokenizer(tokenizer, tools)
    return neutralize_control_markup_in_messages(messages, None, markup), tools, markup


def fit_reasoning_kwargs(tokenizer, kwargs: dict) -> dict:
    if "enable_thinking" not in kwargs and "reasoning_effort" not in kwargs:
        return kwargs
    template = "\n".join(_selected_chat_template_strings(tokenizer, kwargs.get("tools")))
    if kwargs.get("enable_thinking") is False and "reasoning_effort" not in kwargs:
        from core.inference.llama_cpp import _thinking_off_effort

        # Swapped, not added: a processor rejecting enable_thinking would drop "none" with it.
        if _thinking_off_effort(template) == "none":
            kwargs = {
                **{k: v for k, v in kwargs.items() if k != "enable_thinking"},
                "reasoning_effort": "none",
            }
    if "reasoning_effort" in kwargs:
        from core.inference.llama_cpp import _fit_reasoning_effort_to_template

        requested = kwargs["reasoning_effort"]
        fitted = _fit_reasoning_effort_to_template(template, requested)
        kwargs = {k: v for k, v in kwargs.items() if k != "reasoning_effort"}
        # None means the template would likely reject the level, so leave it unset.
        if fitted is not None or requested is None:
            kwargs["reasoning_effort"] = fitted
    return kwargs


def apply_chat_template_for_generation(
    tokenizer,
    messages: list,
    *,
    tools: Optional[list] = None,
    enable_thinking: Optional[bool] = None,
    reasoning_effort: Optional[str] = None,
    preserve_thinking: Optional[bool] = None,
    continue_final_message: bool = False,
    image_marker: Optional[str] = None,
    audio_marker: Optional[str] = None,
) -> str:
    for template in _selected_chat_template_strings(tokenizer, tools):
        messages = turns_the_template_takes(messages, template)
    messages, tools, _markup = neutralize_for_render(tokenizer, messages, tools)
    reasoning_kwargs: dict = {}
    if enable_thinking is not None:
        reasoning_kwargs["enable_thinking"] = enable_thinking
    if reasoning_effort is not None:
        reasoning_kwargs["reasoning_effort"] = reasoning_effort
    if preserve_thinking is not None:
        reasoning_kwargs["preserve_thinking"] = preserve_thinking

    attempts: list[dict] = []
    if tools and reasoning_kwargs:
        attempts.append({"tools": tools, **reasoning_kwargs})
    if tools:
        attempts.append({"tools": tools})
    if reasoning_kwargs:
        attempts.append(dict(reasoning_kwargs))
    attempts.append({})
    # Fit per attempt: sanitizing or a tools-less retry can switch tool_use to default.
    attempts = [fit_reasoning_kwargs(tokenizer, kw) for kw in attempts]

    # A retry without tools= selects "default", which needs its own profile.
    _fallback_markup = _UNPARSED

    def _swept_for(kwargs: dict, msgs: list) -> list:
        nonlocal _fallback_markup
        if not tools or "tools" in kwargs:
            return msgs
        if _markup is None:
            return msgs
        if _fallback_markup is _UNPARSED:
            _fallback_markup = markup_for_tokenizer(tokenizer, None)
        return neutralize_control_markup_in_messages(msgs, None, _fallback_markup)

    _continue_text = trailing_assistant_text(messages) if continue_final_message else None
    _continuing = bool(_continue_text)
    _resumes_thought = (
        continue_final_message and trailing_assistant_resume_kind(messages) == "reasoning_content"
    )
    if _resumes_thought and not template_resumes_thought(tokenizer, tools):
        raise ThoughtUnresumableError()
    _boundary_kwargs = (
        {"add_generation_prompt": False, "continue_final_message": True}
        if _continuing
        else {"add_generation_prompt": True}
    )

    def _render(
        msgs: list,
        boundary: Optional[dict] = None,
        typeerror_fallback: Optional[list] = None,
    ) -> str:
        boundary = _boundary_kwargs if boundary is None else boundary
        last_exc: Optional[Exception] = None
        for kwargs in attempts:
            try:
                return tokenizer.apply_chat_template(
                    _swept_for(kwargs, msgs),
                    tokenize = False,
                    **boundary,
                    **kwargs,
                )
            except TypeError as e:
                last_exc = e
                if typeerror_fallback is not None:
                    try:
                        return tokenizer.apply_chat_template(
                            _swept_for(kwargs, typeerror_fallback),
                            tokenize = False,
                            **boundary,
                            **kwargs,
                        )
                    except Exception:
                        pass
                continue
            except Exception as e:
                last_exc = e
                break
        if last_exc is not None:
            raise last_exc
        raise RuntimeError("apply_chat_template_for_generation: no attempt produced a result")

    def _render_continuation_manually(msgs: list, typeerror_fallback: Optional[list] = None) -> str:
        """Prefix and partial must come from the SAME swept copy."""
        for kwargs in attempts:
            swept = _swept_for(kwargs, msgs)
            try:
                prefix = tokenizer.apply_chat_template(
                    swept[:-1], tokenize = False, add_generation_prompt = True, **kwargs
                )
            except TypeError:
                if typeerror_fallback is None:
                    continue
                swept = _swept_for(kwargs, typeerror_fallback)
                try:
                    prefix = tokenizer.apply_chat_template(
                        swept[:-1], tokenize = False, add_generation_prompt = True, **kwargs
                    )
                except Exception:
                    continue
            partial = trailing_assistant_text(swept) or _continue_text
            return f"{strip_open_reasoning_prefill(prefix)}{partial}"
        raise TypeError("no attempt rendered the continuation prefix")

    def _render_thought_continuation(msgs: list, typeerror_fallback: Optional[list] = None) -> str:
        # Templates render a final thought closed, so there is no boundary to cut at.
        for kwargs in attempts:
            swept = _swept_for(kwargs, msgs)
            try:
                prefix = tokenizer.apply_chat_template(
                    swept[:-1], tokenize = False, add_generation_prompt = True, **kwargs
                )
            except TypeError:
                if typeerror_fallback is None:
                    continue
                swept = _swept_for(kwargs, typeerror_fallback)
                try:
                    prefix = tokenizer.apply_chat_template(
                        swept[:-1], tokenize = False, add_generation_prompt = True, **kwargs
                    )
                except Exception:
                    continue
            return splice_resumed_thought(prefix, swept[-1]["reasoning_content"])
        raise TypeError("no attempt rendered the thought continuation prefix")

    def _render_with_fallback(msgs: list, typeerror_fallback: Optional[list] = None) -> str:
        if _resumes_thought:
            return _render_thought_continuation(msgs, typeerror_fallback)
        try:
            prompt = _render(msgs, typeerror_fallback = typeerror_fallback)
            return _keep_partial_ending(prompt, _continue_text) if _continuing else prompt
        except TypeError:
            if not _continuing:
                raise
            return _render_continuation_manually(msgs, typeerror_fallback)

    # Mappings first: Qwen3.5 renders string arguments as an empty call without raising.
    normalized = _normalize_tool_call_arguments(messages)
    try:
        return _render_with_fallback(normalized, messages if normalized is not messages else None)
    except Exception:
        candidates: list = []
        if normalized is not messages:
            candidates.append(messages)
        split = _split_parallel_tool_calls(normalized)
        if split is not normalized:
            candidates.append(split)
        for candidate in candidates:
            try:
                return _render_with_fallback(candidate)
            except Exception:
                continue
        repaired = _repair_orphan_tool_results(split)
        if repaired is not split:
            try:
                # Split again: gpt-oss renders only tool_calls[0].
                return _render_with_fallback(_split_parallel_tool_calls(repaired))
            except Exception:
                pass
        flattened = flatten_part_lists(normalized, image_marker, audio_marker)
        if flattened is not None:
            try:
                return _render_with_fallback(flattened)
            except Exception:
                pass
        raise


_COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")


def reviewed_code_revision(source) -> Optional[str]:
    if not source:
        return None
    try:
        from utils.paths import is_local_path
        from utils.utils import hf_cache_snapshot_dir_for_repo

        if is_local_path(str(source)):
            return None
        snapshot = hf_cache_snapshot_dir_for_repo(str(source))
    except Exception as exc:
        logger.debug("Could not read the cached commit for %s: %s", source, exc)
        return None
    name = snapshot.name if snapshot is not None else ""
    return name if _COMMIT_SHA_RE.match(name) else None


def reviewed_code_pin(model_info: dict, template_source) -> dict:
    try:
        from utils.paths import is_local_path
        if is_local_path(str(template_source)):
            return {}
    except Exception:
        pass
    pins = model_info.get("remote_code_revisions") or {}
    revision = pins.get(str(template_source))
    if revision:
        return {"revision": revision}
    # Unknown commit: use only cached files, never fetch unreviewed code.
    return {"local_files_only": True}


def resolve_native_chat_template(
    model_info: dict,
    active_model_name,
    hf_token = None,
):
    """None means fetch failed (retried); False means the repo has no template."""
    native_tpl = model_info.get("native_chat_template")
    if native_tpl is not None:
        return native_tpl
    # A LoRA adapter's native template lives on the base model, not the adapter id.
    template_source = model_info.get("base_model") or active_model_name
    if not template_source:
        return None
    trust_remote_code = bool(model_info.get("trust_remote_code", False))
    pin_kwargs = reviewed_code_pin(model_info, template_source) if trust_remote_code else {}
    try:
        from core.inference.template_capabilities import show_tools
        from transformers import AutoTokenizer

        nt = AutoTokenizer.from_pretrained(
            template_source,
            token = hf_token if hf_token and hf_token.strip() else None,
            trust_remote_code = trust_remote_code,
            **pin_kwargs,
        )
        native_tpl = show_tools(nt.chat_template) or nt.chat_template or False
    except Exception as exc:
        logger.warning("Could not load native chat template for '%s': %s", template_source, exc)
        # Do not cache False on a failed fetch: it would pin the tool-dropping override.
        return None
    model_info["native_chat_template"] = native_tpl
    return native_tpl


def render_native_template(
    *,
    model_info: dict,
    active_model_name: Optional[str],
    messages: list,
    tools: list,
    enable_thinking: Optional[bool] = None,
    reasoning_effort: Optional[str] = None,
    preserve_thinking: Optional[bool] = None,
    continue_final_message: bool = False,
    apply_fn = None,
    hf_token: Optional[str] = None,
    return_metadata: bool = False,
):
    if apply_fn is None:
        apply_fn = apply_chat_template_for_generation
    native_tpl = resolve_native_chat_template(model_info, active_model_name, hf_token)
    if not native_tpl:
        return None

    tokenizer = model_info.get("tokenizer") or model_info.get("processor")
    if tokenizer is None:
        return None
    tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
    # Shallow copy: mutating the shared tokenizer.chat_template races concurrent requests.
    try:
        render_tokenizer = copy.copy(tokenizer)
        render_tokenizer.chat_template = native_tpl
    except Exception as exc:
        logger.warning(
            "Could not clone tokenizer for native-template render of '%s': %s",
            active_model_name,
            exc,
        )
        return None
    try:
        with_tools = apply_fn(
            render_tokenizer,
            messages,
            tools = tools,
            enable_thinking = enable_thinking,
            reasoning_effort = reasoning_effort,
            preserve_thinking = preserve_thinking,
            continue_final_message = continue_final_message,
        )
        no_tools = apply_fn(
            render_tokenizer,
            messages,
            tools = None,
            enable_thinking = enable_thinking,
            reasoning_effort = reasoning_effort,
            preserve_thinking = preserve_thinking,
            continue_final_message = continue_final_message,
        )
    except Exception as exc:
        logger.warning(
            "Native-template tool render failed for '%s': %s",
            active_model_name,
            exc,
        )
        return None
    if tools and with_tools == no_tools:
        return None
    if return_metadata:
        return ChatTemplateRenderResult(
            with_tools,
            _detect_reasoning_channel_markers_from_templates(
                _selected_template_strings_from_value(native_tpl, tools)
            ),
            # Gate healing and execution on NATIVE: "default" can advertise tools dropped by "tool_use" (#7066).
            neutralize_tool_descriptions(
                tools, None, markup_for_tokenizer(render_tokenizer, tools)
            ),
        )
    return with_tools


def render_with_native_template_fallback(
    *,
    formatted_prompt: str,
    tokenizer,
    model_info: dict,
    active_model_name: Optional[str],
    messages: list,
    tools: Optional[list],
    enable_thinking: Optional[bool] = None,
    reasoning_effort: Optional[str] = None,
    preserve_thinking: Optional[bool] = None,
    continue_final_message: bool = False,
    apply_fn = None,
    hf_token: Optional[str] = None,
    return_metadata: bool = False,
):
    live_markers = detect_reasoning_channel_markers(tokenizer, tools = tools)

    def _result(
        prompt: str,
        markers = live_markers,
        advertised = None,
    ):
        if return_metadata:
            if advertised is None and tools:
                advertised = neutralize_tool_descriptions(
                    tools, None, markup_for_tokenizer(tokenizer, tools)
                )
            return ChatTemplateRenderResult(prompt, markers, advertised)
        return prompt

    if not tools:
        # Gemma 4 may reason despite a marker-free override: use live no-tools markers, not cached tool-prompt ones.
        markers = live_markers
        if markers is None:
            markers = detect_reasoning_channel_markers_from_model_info(
                tokenizer, model_info, tools = None
            )
        return _result(formatted_prompt, markers)
    if apply_fn is None:
        apply_fn = apply_chat_template_for_generation
    try:
        probe_no_tools = apply_fn(
            tokenizer,
            messages,
            tools = None,
            enable_thinking = enable_thinking,
            reasoning_effort = reasoning_effort,
            preserve_thinking = preserve_thinking,
            continue_final_message = continue_final_message,
        )
    except Exception as exc:
        logger.warning(
            "No-tools probe failed for '%s'; keeping the existing tools prompt: %s",
            active_model_name,
            exc,
        )
        return _result(formatted_prompt)
    if formatted_prompt != probe_no_tools:
        return _result(formatted_prompt)
    native_prompt = render_native_template(
        model_info = model_info,
        active_model_name = active_model_name,
        messages = messages,
        tools = tools,
        enable_thinking = enable_thinking,
        reasoning_effort = reasoning_effort,
        preserve_thinking = preserve_thinking,
        continue_final_message = continue_final_message,
        apply_fn = apply_fn,
        hf_token = hf_token,
        return_metadata = return_metadata,
    )
    if native_prompt:
        logger.info(
            "Override template for '%s' dropped tool schemas; using the model's "
            "native template for this tool-calling turn.",
            active_model_name,
        )
        return native_prompt
    return _result(formatted_prompt)
