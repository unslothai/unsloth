# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Dependency-light wrapper around tokenizer.apply_chat_template, dropping reasoning/tools kwargs
for templates that reject them; shared native fallback for transformers and MLX."""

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

logger = logging.getLogger(__name__)

# "Not JSON we can walk", distinct from a payload that legitimately decodes to None.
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
# A header names at most a tool; a longer held header is content after all.
_INKLING_HEADER_MAX_LEN = 128

# Both header prefixes occur: the first header arrives without the prompt's "<|start|>assistant".
_ATEM_REASONING_RECIPIENT = "self"
_ATEM_REPLY_RECIPIENT = "user"
_ATEM_CLOSE = "<|eom|>"
_ATEM_END_OF_TURN = "<|eot|>"
# <|eom|> ends a block, <|eot|> ends the whole turn; either terminates the block in hand.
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
# Generous, not a name cap: keeps the holdback below at least as long as any real header.
_ATEM_RECIPIENT_MAX_LEN = 256
_ATEM_HEADER_RE = re.compile(
    r"(?:<\|start\|>assistant )?to=(?P<recipient>[^<\s]{1,%d})<\|message\|>"
    % _ATEM_RECIPIENT_MAX_LEN
)
# A partially streamed header tail: a recipient name, then a prefix of "<|message|>".
_ATEM_PARTIAL_TAIL_RE = re.compile(
    r"[^<\s]*(?:<(?:\|(?:m(?:e(?:s(?:s(?:a(?:g(?:e(?:\|)?)?)?)?)?)?)?)?)?)?"
)
# Longest holdback, derived from the same bound so the two cannot drift apart.
_ATEM_HEADER_MAX_LEN = len("<|start|>assistant to=") + _ATEM_RECIPIENT_MAX_LEN + len("<|message|>")
# Call syntax from the response_template grammar the checkpoint ships.
_ATEM_INVOKE_OPEN_RE = re.compile(r'<atem:invoke\b[^>]*?\bname="(?P<name>[^"]+)">')
_ATEM_INVOKE_CLOSE = "</atem:invoke>"
_ATEM_PARAMETER_RE = re.compile(
    r'<atem:parameter\b[^>]*?\bname="(?P<key>[^"]+)"[^>]*?>(?P<value>.*?)</atem:parameter>',
    re.DOTALL,
)
# The template wraps calls in this; the grammar does not model it, so it is framing.
_ATEM_CALLS_ENVELOPE = ("<atem:function_calls>", "</atem:function_calls>")
_ATEM_TAG_START_RE = re.compile(r"</?atem:")
# Every call-syntax tag, so a half-cut one is still recognised; names end at a word boundary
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
    # Phi-4 Mini closes with "<|/tool|>" / "<|/tool_call|>".
    r"\|/?(?:(?:start|end)_(?:header_id|of_role)|tool(?:_call|_response)?"
    # Kimi K2 / Moonshot wrap history in a section and begin/end call pairs; none is the short tool_call spelling, so a paste could fabricate a call.
    r"|tool_calls?(?:_section)?_(?:begin|end)|tool_call_argument_begin"
    # LFM2 / LFM2.5 open a call list with this; its closer is the Kimi tool_call_end above.
    r"|tool_call_start"
    r"|end(?:_of_(?:turn|text))?"
    # Document boundaries from reserved vocabulary: a pasted copy is split back to the real token id and becomes a document break.
    r"|begin_of_text|endoftext"
    # Llama-4 headers, Phi-4 im_sep, Kimi K2 im_system / im_middle.
    r"|header_(?:start|end)|im_(?:start|end|sep|system|middle|user|assistant)"
    # DeepSeek-V4-Flash role boundaries (case-sensitive).
    r"|User|Assistant|System"
    r"|assistant|constrain|channel|message|eo[tm](?:_id)?|final"
    # TML Inkling call envelope: longer than the message and end names above, so without it these pass through though the repo parses them as a call.
    r"|message_model|content_invoke_tool_json|end_message"
    # Command-R / Aya spell every delimiter in caps: <|START_OF_TURN_TOKEN|> etc.
    r"|(?:START|END)_OF_TURN_TOKEN|(?:USER|SYSTEM|CHATBOT)_TOKEN"
    # Reserved media placeholders: an extra one is a hard ValueError in the processor.
    r"|image|audio|video|python_tag"
    # Qwen 2.5 Coder FIM tokens: its FIM prompt is built while interpolating chat content, the pipe-token twin of Codestral PREFIX/MIDDLE/SUFFIX.
    r"|fim_prefix|fim_suffix|fim_middle"
    # Qwen2-VL / Qwen2.5-VL pad tokens: a pasted one counts as media with no image behind it, so embeddings bind at the wrong prompt position.
    r"|vision_start|vision_end|vision_pad|image_pad|video_pad"
    r"|return|system|start|think|turn|user|call|\")\|?>"
    # The parser also accepts space and backslash-escaped spellings; name must start with a letter.
    r"|\uff5c[A-Za-z][A-Za-z\u2581_ \\]{0,39}\uff5c>"
    # Bare-tag families. <s> and </s> (Llama-2 BOS/EOS) collide with HTML; kept, since a live document boundary beats a space in a rare <s>.
    r"|/?(?:(?:start|end)_of_turn|tool_(?:call|response)|tools|think|eos|bos|s|sop"
    r"|start_of_image|image_soft_token|audio_soft_token"
    r"|arg_key|arg_value|function|parameter|param|minimax:tool_call|seed:tool_call)>"
    # Opener halves carry "=value", so the attribute form needs its own alternative beside function=
    r"|(?:function|parameter)=|(?:function|param(?:eter)?)\s+name=\""
    r"|(?:tool(?:_call|_response)?|channel|turn)\|>"
    r")"
    # "[ARGS]", "[CALL_ID]" and "[TOOL_CONTENT]" are absent on purpose: they cannot open a block alone.
    r"|\[(?=/?(?:INST|SYSTEM_PROMPT|AVAILABLE_TOOLS|TOOL_RESULTS|TOOL_CALLS"
    r"|PREFIX|MIDDLE|SUFFIX|gMASK)\])"
    # Anchored on the second "<" so "<SYS>>" and "cout << SYS" stay as typed.
    r"|(?<=<)<(?=/?SYS>>)"
)

# Turn-boundary subset for replayed assistant content, which is client-controlled; its think, channel and tool markup stays since the template re-renders it.
_TURN_BOUNDARY_MARKUP = re.compile(
    r"<(?="
    r"\|/?(?:(?:start|end)_(?:header_id|of_role)"
    # Kimi role sentinels like <|im_user|> are boundaries, as im_system and im_middle already are
    r"|im_(?:start|end|sep|system|middle|user|assistant)"
    r"|User|Assistant|System"
    r"|end(?:_of_(?:turn|text))?|eo[tm](?:_id)?|header_(?:start|end)"
    # Document boundaries are never assistant structure, so unlike think/tool markup they stay replayable
    r"|begin_of_text|endoftext"
    r"|(?:START|END)_OF_TURN_TOKEN|(?:USER|SYSTEM|CHATBOT)_TOKEN"
    # A replayed media placeholder has no processor media behind it and fails Gemma/mllama count checks
    r"|image|audio|video|python_tag"
    # Qwen 2.5 Coder builds its fill-in-the-middle prompt from these three tokens (pipe-token form)
    r"|fim_prefix|fim_suffix|fim_middle"
    # Qwen2-VL reserves these for its processor; a pasted one misbinds embeddings with no image
    r"|vision_start|vision_end|vision_pad|image_pad|video_pad"
    # Tool RESULT / CATALOG markup forges trusted context; tool CALL spellings are the assistant's own.
    r"|tool_response|tool"
    r"|assistant|return|system|start|turn|user|call)\|?>"
    # DeepSeek-V4.1 rejects this marker in string content and treats text-block copies as images.
    r"|\uff5c(?:User|Assistant|(?:begin|end)\u2581of\u2581sentence|deepseek_image)\uff5c>"
    # Optional slash: Gemma delimiters are bare tags, so a replayed </start_of_turn> is a boundary too
    r"|/?(?:(?:start|end)_of_turn|eos|bos|s|sop|tool_response|tools"
    r"|start_of_image|image_soft_token|audio_soft_token)>"
    r"|(?:turn|tool_response)\|>"
    r")"
    # Mistral renders assistant content verbatim, so a replay can forge observation and catalog blocks; TOOL_CALLS stays out since the assistant emits it.
    r"|\[(?=/?(?:INST|SYSTEM_PROMPT|AVAILABLE_TOOLS|TOOL_RESULTS"
    r"|PREFIX|MIDDLE|SUFFIX|gMASK)\])"
    # Llama-2 <<SYS>> is a boundary like [SYSTEM_PROMPT]; only the first user turn emits it
    r"|(?<=<)<(?=/?SYS>>)"
)


# Per codec, not the chat sweep: this text is spoken, so a literal like <s> must stay; a pasted codec closer would truncate or garble the audio.
_MOSS_TTS_MARKUP = re.compile(
    r"<(?=/?user_inst>|\|(?:im_(?:start|end)|audio(?:_start|_end|_pad)?"
    r"|vision_pad|video_pad)\|>)"
)
_TTS_MARKUP_BY_CODEC = {
    # Only these three: "say <custom_token_999>" is ordinary text here.
    "snac": re.compile(r"<(?=custom_token_[234]>|\|eot_id\|>)"),
    # <|task_tts|><|start_content|>{text}<|end_content|><|start_global_token|>, stop <|im_end|> and </s>.
    "bicodec": re.compile(
        r"<(?=\|(?:task_tts|(?:start|end)_(?:content|global_token|semantic_token)"
        r"|im_end)\|>|/s>)"
    ),
    # Dac prompt wraps {text} in text_start/text_end, then audio_start; stops at im_end or audio_end
    "dac": re.compile(
        r"<(?=\|(?:im_(?:start|end)|text_(?:start|end)|audio_(?:start|end)"
        r"|global_features_(?:start|end))\|>)"
    ),
    # The processor tokenizes flat, so a [1] anywhere starts a speaker turn; add_special_tokens makes document boundaries forgeable from the text.
    "csm": re.compile(r"\[(?=\d+\])|<(?=\|(?:AUDIO|audio_eos|begin_of_text|end_of_text)\|>)"),
    # Higgs TTS 2 scene/role boundaries precede audio; spoken text and scene are inserted verbatim
    "higgs_tts2": re.compile(
        r"<(?=\|(?:begin_of_text|end_of_text|start_header_id|end_header_id"
        r"|scene_desc_start|scene_desc_end|eot_id|audio_out_bos|AUDIO_OUT"
        r"|audio_eos|reserved_special_token_6)\|>)"
    ),
    # Higgs v3 tokenizes user text directly before adding its own <|audio|> boundary.
    "higgs_tts3": re.compile(r"<(?=\|(?:tts|ref_audio|ref_text|text|audio)\|>)"),
    "minimax_music3": re.compile(
        r"<(?=\|(?:im_(?:start|end)|caption_(?:start|end)|lyrics_(?:start|end)"
        r"|audio_(?:start|end|cfg))\|>)"
    ),
    # MOSS Local/Nano wrap client text in user_inst within ChatML; other sentinels are codec placeholders
    "moss_tts_local": _MOSS_TTS_MARKUP,
    "moss_tts_nano": _MOSS_TTS_MARKUP,
}
# Unknown codecs get the union: narrower than the chat sweep, yet assumes no unseen prompt shape
_TTS_MARKUP_DEFAULT = re.compile(
    "|".join(f"(?:{pattern.pattern})" for pattern in _TTS_MARKUP_BY_CODEC.values())
)


# Delimiter-shaped: <...> or [...] without whitespace; plain added tokens like words are left alone
_DELIMITER_SHAPED = re.compile(r"\A(?:<[^\s<>]{1,60}>|\[[^\s\[\]]{1,40}\])\Z")
# Bracket half skips quotes and digits (Jinja indexing). Attribute arm matches MiniCPM-5 and MiniMax-M2 openers; without it client text can open a call.
_TEMPLATE_DELIMITERS = re.compile(
    '<[A-Za-z_][A-Za-z0-9_.\\-]{0,38}\\s+[A-Za-z_][A-Za-z0-9_.\\-]{0,38}="[^"<>]{0,60}">'
    # Before the single-angle arm, which would match Llama-2's inner "<SYS>".
    "|<</?[A-Za-z_][A-Za-z0-9_.\\-]{0,38}>>"
    "|<[^\\s<>'\"]{1,60}>"
    "|\\[/?[A-Za-z_][A-Za-z0-9_.\\-]{0,38}\\]"
)
# Comments never reach the prompt; gptoss mentions "<|final|>" only in one.
_JINJA_COMMENT = re.compile(r"\{#.*?#\}", re.S)
# Metadata sits within a block, never as an opener, so it cannot start or close anything alone
_BLOCK_METADATA = frozenset({"[ARGS]", "[CALL_ID]", "[TOOL_CONTENT]"})
# Phi-3 builds role sentinels by concatenation ("+" or "~"), so no literal appears.
_DYNAMIC_PIPE_ROLE = re.compile(r"""['"]<\|['"]\s*[+~]|[+~]\s*['"]\|>['"]""")
# Closed on purpose: broad <|word|> matches re-enable rewrites; closers alone leave live envelopes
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
# The name is filled at render time: "<function=pay>" must break on a "<function=example>" template.
_DYNAMIC_OPENER = re.compile(r"\A<(/?[A-Za-z_][A-Za-z0-9_.\-]{0,30})=[^\s<>]*>\Z")
# The attribute spelling of the same thing: the value is the render-time name.
_DYNAMIC_ATTR_OPENER = re.compile(
    r"\A<([A-Za-z_][A-Za-z0-9_.\-]{0,38})\s+([A-Za-z_][A-Za-z0-9_.\-]{0,38})=\"[^\"<>]{0,60}\">\Z"
)


# tool_call_parser accepts the space and backslash-escaped DeepSeek spellings too.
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
    """Render an untrusted template, raising TimeoutError once ``timeout`` passes: a loop in it must
    not hold up a load."""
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
    """The DeepSeek opener alternation from tool_call_parser: all five llama.cpp spellings, or None."""
    try:
        from core.inference.tool_call_parser import (
            _DEEPSEEK_OPEN_RE_SRC,
            TOOL_XML_SIGNALS,
        )
    except Exception:  # pragma: no cover - parser unavailable
        return None
    # Outer-block alternation and fullwidth parser signals, incl. the per-call tool call begin token
    signals = [
        re.escape(signal)
        for signal in TOOL_XML_SIGNALS
        if isinstance(signal, str) and signal.startswith("<\uff5c") and signal.endswith("\uff5c>")
    ]
    return "|".join([_DEEPSEEK_OPEN_RE_SRC, *signals]) if signals else _DEEPSEEK_OPEN_RE_SRC


def _marker_pattern_source(marker: str) -> str:
    """The regex for one harvested marker: exact, unless its name is dynamic."""
    fullwidth = _FULLWIDTH_MARKER.match(marker)
    if fullwidth:
        # Reuse the parser's own alternation so the two cannot drift.
        deepseek = _deepseek_opener_pattern()
        if deepseek is not None and re.fullmatch(deepseek, marker):
            return deepseek
        # Otherwise every separator position accepts the three spellings the parser accepts.
        name = fullwidth.group(1)
        parts = re.split("[\u2581_ ]", name)
        if len(parts) > 1:
            return "<\uff5c" + _ALIAS_SEPARATORS.join(re.escape(p) for p in parts) + "\uff5c>"
    dynamic = _DYNAMIC_OPENER.match(marker)
    if dynamic:
        return "<" + re.escape(dynamic.group(1)) + "=[^\\s<>]*>"
    attr = _DYNAMIC_ATTR_OPENER.match(marker)
    if attr:
        # Whitespace is loose: a template's one space may stand for several a client sends, same envelope
        return "<" + re.escape(attr.group(1)) + "\\s+" + re.escape(attr.group(2)) + '="[^"<>]*">'
    return re.escape(marker)


def _template_strings(chat_template) -> list:
    """Every template body in any shape (string, dict or list), since named templates hold literals too."""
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
    """The delimiter-shaped entries of a vocabulary, for a caller that cannot keep it all."""
    return [t for t in tokens or () if isinstance(t, str) and _DELIMITER_SHAPED.match(t)]


class ModelMarkup:
    """The markers one model actually treats as structure, and the patterns for them. Built from the
    model's own chat template and token list rather than from the curated patterns below, because
    a vocabulary is authoritative where a hand-written list cannot be: it covers a sentinel this
    module never enumerated, and it leaves alone one that belongs to some other family. A Llama-3
    checkpoint has no "</think>" in either place, so a user pasting a script that contains one
    keeps their text byte-for-byte (#7066)."""

    __slots__ = (
        "control",
        "boundary",
        "markers",
        "rewrite_control",
        "rewrite_boundary",
        # Named template this profile was chosen for; lets a caller spot the wrong profile after sanitizing
        "selected_with_tools",
        # Mistral's templates raise unless every tool-call id is nine alphanumerics.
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
        # Unrecognised markers count as boundaries: a replayed assistant turn is client text, and a forged turn costs more than a spaced one.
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
    """A pattern matching any of *markers*, longest first so no prefix shadows a longer one."""
    if not markers:
        return None
    return re.compile(
        "|".join(_marker_pattern_source(m) for m in sorted(markers, key = len, reverse = True))
    )


# Llama-3.1 emits "{{ bos_token }}", so the literal never appears in the template text.
_SPECIAL_TOKEN_VARIABLES = (
    "bos_token",
    "eos_token",
    "pad_token",
    "unk_token",
    "sep_token",
    "cls_token",
    "mask_token",
)


# Mistral templates: "{%- if not tool_call.id is defined or tool_call.id|length != 9 %}" then raise.
_NINE_CHAR_ID_CHECK = re.compile(
    r"""(?:\b(?:id|tool_call_id)|\[\s*['"](?:id|tool_call_id)['"]\s*\])\s*\|\s*length\s*\)?\s*(?:!=|==|<=|>=|<|>)\s*9\b"""
)
_NINE_CHAR_ID = re.compile(r"[A-Za-z0-9]{9}")
_BASE62 = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"


def _nine_char_id(original: str, attempt: int = 0) -> str:
    """A stable nine-alphanumeric stand-in for *original*: the same id maps the same way on every round."""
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
    """Profile one model's structural markers, or None when nothing is known about it. None means
    "sweep everything the curated patterns know", which is the safe direction for a model whose
    template and vocabulary could not be read."""
    markers: set = set()
    for token in tokens or ():
        # Vocab is six figures, few are delimiters; the cheap first-character test runs before the regex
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
        # Blanked rather than removed, so every offset the index check relies on survives.
        body = _JINJA_COMMENT.sub(lambda m: " " * len(m.group(0)), body)
        nine_char_ids = nine_char_ids or bool(_NINE_CHAR_ID_CHECK.search(body))
        expressions = _jinja_expression_spans(body)
        for match in _TEMPLATE_DELIMITERS.finditer(body):
            marker = match.group(0)
            if marker.startswith("[") and _within(expressions, match.start()):
                # A template emitting "{{ bos_token }}" never spells it in the text, and a partial vocabulary may not harvest it: resolve it from the tokenizer
                continue
            if marker in _BLOCK_METADATA:
                continue
            # Qwen's "<function-name>" placeholders are prose, not structure.
            if marker in known or _CONTROL_MARKUP.search(marker):
                markers.add(marker)
        # A template that emits "{{ bos_token }}" inserts and tokenizes that value as a document boundary, but its
        # concrete spelling is never in the template text. The vocabulary pass covers it only when the token was
        # harvested, which a partial or stubbed vocabulary does not guarantee, so resolve it from the tokenizer
        # (#7066).
        for name, value in (specials or {}).items():
            if not isinstance(value, str) or not value:
                continue
            if not any(name in code for code in _jinja_code(body)):
                continue
            # Shape, not the curated pattern: this is for unknown-family boundaries.
            if value in known or _DELIMITER_SHAPED.match(value):
                markers.add(value)
        if _DYNAMIC_PIPE_ROLE.search(body):
            markers.update(f"<|{role}|>" for role in _ROLE_NAMES)
        # The example spelling lets the dynamic rule match any render-time name.
        for built in _CONCATENATED_OPENER.findall(body):
            markers.add(f"<{built}=example>")
    return ModelMarkup(markers, bool(tools), nine_char_ids) if markers else None


def _spaced_out(pattern, text: str) -> str:
    """Insert one space after every marker opener *pattern* found."""
    if not text or ("<" not in text and "[" not in text):
        return text
    return pattern.sub(r"\g<0> ", text)


def _spaced_out_markers(pattern, text: str) -> str:
    """Insert one space after the opener of every whole marker *pattern* matches."""
    if not text or ("<" not in text and "[" not in text):
        return text
    return pattern.sub(lambda m: m.group(0)[0] + " " + m.group(0)[1:], text)


def neutralize_control_markup(text: str, markup: "ModelMarkup" = None) -> str:
    """Spaces out the opener so it is no delimiter; a plain space, since U+2060 can fall back to byte junk. A model profile breaks only its own markers."""
    if markup is not None:
        return _spaced_out_markers(markup.control, text) if markup.control else text
    return _spaced_out(_CONTROL_MARKUP, text)


def neutralize_turn_boundary_markup(text: str, markup: "ModelMarkup" = None) -> str:
    """Break only the turn-boundary sentinels, for replayed assistant text (#7066)."""
    if markup is not None:
        return _spaced_out_markers(markup.boundary, text) if markup.boundary else text
    return _spaced_out(_TURN_BOUNDARY_MARKUP, text)


def neutralize_tts_prompt_text(text: str, audio_type = None) -> str:
    """Breaks only the active codec's delimiters in the TTS prompt; spoken text must survive byte-exact."""
    return _spaced_out(_TTS_MARKUP_BY_CODEC.get(audio_type, _TTS_MARKUP_DEFAULT), text)


def build_dac_tts_prompt(text: str) -> str:
    return f"<|im_start|>\n<|text_start|>{text}<|text_end|>\n<|audio_start|>\n"


# canopylabs/orpheus-3b-0.1-ft speakers, in the README's order. The prompt reads "{voice}: {text}".
ORPHEUS_VOICES = ("tara", "leah", "jess", "leo", "dan", "mia", "zac", "zoe")


def tts_voice_options(audio_type) -> Optional[list]:
    """Voices in audio.cpp audio_options shape, else None; unset keeps the unprefixed prompt."""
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
    """*text* with the chosen speaker prefix, when the codec takes one and a voice was picked."""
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
    """Iterative so a deep client schema cannot exhaust the stack (500). A colliding rewritten key keeps the last value; keeping it raw would restore markup."""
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


# Media payloads stay opaque, gated on the part's own type: "data" is a normal key elsewhere.
_TOOL_RESULT_ROLES = frozenset({"tool", "ipython"})
# Gemma-4 maps "assistant" onto "model", so both name the replayed turn.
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
    # A break at a carrier's start is trimmed by some renderers, so the opener walks into the next carrier.
    for index in range(len(pieces) - 1):
        if contiguous is not None and not contiguous[index]:
            continue  # a media or JSON part sits here; nothing crosses it.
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
    """Adjacent text parts are joined before sweeping, since a marker split across two survives per part."""
    parts: list = []
    for part in content:
        if isinstance(part, str):
            parts.append(rewrite(part))
        elif isinstance(part, dict):
            # isinstance first: "type" can be unhashable in untyped request dicts.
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
        # Keep each carrier's own text: Llama-3.1 serializes the list in order.
        run = [texts[index] for index in carriers]
        # Opener moves only between truly adjacent carriers, not across an image or JSON part.
        redistributed = _redistribute_swept(
            run,
            rewrite,
            [carriers[i + 1] == carriers[i] + 1 for i in range(len(carriers) - 1)],
        )
        if redistributed is None:
            # Across a non-text part, moving the opener is less harm than collapsing all text.
            redistributed = _redistribute_swept(run, rewrite)
        if redistributed is None:
            # Last resort, unreachable for every known marker; kept because collapsing is safer than a marker surviving a renderer that trims parts.
            redistributed = [rewrite(trimmed)] + [""] * (len(carriers) - 1)
        for index, text in zip(carriers, redistributed):
            part = parts[index]
            merged[index] = text if isinstance(part, str) else {**part, "text": text}
    if not merged:
        return parts
    return [merged.get(index, part) for index, part in enumerate(parts)]


def _differs(new, old) -> bool:
    """RecursionError counts as changed so the request cannot 500; client picks depth (issue 7066)"""
    try:
        return new != old
    except RecursionError:
        return True


def _neutralize_argument_leaves(value, markup = None):
    """Break control markup in every string leaf (keys included) of *value*."""
    rewrite = neutralize_control_markup if markup is None else markup.rewrite_control
    return _neutralize_leaves(value, rewrite, warn_on_key_collision = True)


def _neutralized_arguments(arguments, markup = None):
    """parse with ``json.loads`` before rewriting so decoded escapes cannot forge a turn; keep clean input byte-identical."""
    if isinstance(arguments, str):
        decoded = safe = _UNPARSED
        try:
            decoded = json.loads(arguments)
            safe = _neutralize_argument_leaves(decoded, markup)
        # RecursionError: json.loads and the walk blow the stack near 1000 levels.
        except (ValueError, TypeError, RecursionError):
            decoded = safe = _UNPARSED
        if decoded is not _UNPARSED:
            # _differs, not "!=": deep comparison recurses in C and can blow the stack.
            if _differs(safe, decoded):
                # ensure_ascii keeps a decoded lone surrogate escaped, else the request is unencodable.
                return json.dumps(safe, ensure_ascii = True)
            # Duplicate keys: json.loads keeps the last value while the template renders the raw string.
            rewrite = neutralize_control_markup if markup is None else markup.rewrite_control
            if rewrite(arguments) != arguments:
                return json.dumps(safe, ensure_ascii = True)
            return None
    new_arguments = _neutralize_argument_leaves(arguments, markup)
    # Same guard for pre-decoded arguments, which skip json.loads, so never depth-limited.
    return new_arguments if _differs(new_arguments, arguments) else None


def _replayed_ids(msg: dict):
    """Every tool-call id a message carries, on the call side and the result side."""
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
    """Remaps replayed tool-call ids so each call keeps its result: suffixes collisions (Gemma), or nine alphanumerics for Mistral."""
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
    # Reserved first: a rewritten id must never be handed an untouched id's value.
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
    """Ids that aren't nine alphanumerics get distinct ones that are."""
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
    """Sweeps nested and flat call shapes, since templates pick between them by truthiness; the rewrite is identity on dispatchable names."""

    def _field_updates(source: dict) -> dict:
        updates: dict = {}
        name = source.get("name")
        if isinstance(name, str) and name:
            new_name = neutralize_control_markup(name, markup)
            if new_name != name:
                updates["name"] = new_name
        # Harmony concatenates "content_type" straight before "<|message|>".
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
        # Kimi interpolates the id inside the call envelope; same rewrite as tool_call_id so pairs match.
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
            # No "function" object is invented for a call that never had one.
            merged["function"] = {**function, **nested_updates}
        out.append(merged)
    return out


def sweep_cache() -> dict:
    """Caller-owned cache, kept out of module state so message text is never retained past the request."""
    return {}


def _memoized(rewrite, cache: dict):
    """Wrap *rewrite* so repeated text is rewritten once per cache."""
    store = cache.get(rewrite)
    if store is None:
        store = cache[rewrite] = {}

    def cached(text: str):
        # Membership, not "or": a rewrite legitimately returns "" for "".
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
    """User, system and tool turns lose every marker; assistant turns keep think and tool markup."""
    if not messages:
        return messages
    changed = False
    out: list = []
    id_map = _injective_id_map(messages, markup)
    for msg in messages:
        if not isinstance(msg, dict):
            out.append(msg)
            continue
        # isinstance, not truthiness: a role can be an int in untyped request dicts.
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
        # The role is rendered too (Llama-3.1 header), so it is neutralized as well.
        raw_role = msg.get("role")
        if isinstance(raw_role, str) and raw_role:
            new_role = neutralize_control_markup(raw_role, markup)
            # Templates compare roles case-sensitively, so a known role is canonicalized.
            if role in _SCHEMA_ROLES and new_role != role:
                new_role = role
            # Role end spells Phi-3's terminator, so fall back to user; padding gets trimmed.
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
        # Gemma-4 renders a tool result's "name" when tool_call_id matches no call.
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
        # Header-joined recipient: markup forged a system turn (#7066); never holds delimiters.
        recipient = msg.get("recipient")
        if isinstance(recipient, str) and recipient:
            new_recipient = neutralize_control_markup(recipient, markup)
            if new_recipient != recipient:
                updates["recipient"] = new_recipient
        # The template wraps reasoning itself, so it must never carry its own delimiters: full rewrite.
        for field in ("reasoning", "reasoning_content", "thinking"):
            value = msg.get(field)
            if isinstance(value, str) and value:
                new_value = neutralize_control_markup(value, markup)
                if new_value != value:
                    updates[field] = new_value
        # Gemma-4's legacy assistant-level "tool_responses": format_tool_response_block renders the name and every
        # leaf, so markup there closes "<|tool_response>" and opens a model turn. Tool output, so the full rewrite.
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
                # Llama-3.1 serializes mapping content with tojson and /generate/stream takes raw dicts, so object
                # values reach the prompt as live structure too (#7066).
                new_content = _neutralize_leaves(content, rewrite)
            elif isinstance(content, list):
                # Nothing resolves media inside a tool result; Llama-3.1 serializes it with tojson.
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
            out.append(merged)
            changed = True
        else:
            out.append(msg)
    return out if changed else messages


def neutralize_tool_descriptions(
    tools,
    cache: dict = None,
    markup = None,
):
    """Neutralizes the tool catalog: every declaration string is prompt text, so markup can forge a system turn; a markup name drops the tool."""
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
        # Both spellings: an empty function can sit beside a flat name, and the identity that dispatches must be checked, not just the nested one.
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
        # Both levels: OpenAI nests the schema under "function", MCP carries "input_schema" on the entry itself.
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


# Machine-valued schema positions are forwarded verbatim to execute_tool, so never rewrite them.
_SCHEMA_KEYED_IDENTIFIERS = frozenset(
    {
        "properties",
        "patternProperties",
        "$defs",
        "definitions",
        # Both dependent* keywords are keyed BY a property name, and dependentRequired's values are property-name
        # lists too, so it is checked on both sides below. "dependencies" is draft-07's spelling of both, so keyed and
        # list-valued as well.
        "dependentSchemas",
        "dependentRequired",
        "dependencies",
        # Keyed by vocabulary URI, so its keys are identifiers like a property name.
        "$vocabulary",
    }
)
_SCHEMA_KEYED_LIST_IDENTIFIERS = frozenset({"dependentRequired", "dependencies"})
# "pattern" and "default" too: a grammar forces the model to match the rewritten value.
_SCHEMA_VALUED_IDENTIFIERS = frozenset(
    {
        "enum",
        "const",
        "required",
        "pattern",
        "default",
        # Under format assertion the server enforces it; a rewrite targets another contract.
        "format",
        # contentEncoding and contentMediaType are machine-valued strings a validator decodes against; contentSchema stays out since the scan reads it.
        "contentEncoding",
        "contentMediaType",
        # Discriminator leaves are machine-valued identifiers; server resolves the original.
        "discriminator",
        # xml name, namespace, prefix are identifiers; a rewrite advertises unproduced names.
        "xml",
        # References are resolved, not read; "$ref" can also name an external URI.
        "$ref",
        "$id",
        "$anchor",
        "$schema",
        "$dynamicRef",
        "$dynamicAnchor",
        # Draft-2019-09 and draft-04 spellings of the same resolution targets.
        "$recursiveRef",
        "$recursiveAnchor",
        "id",
    }
)


def _first_unsafe_leaf(value, markup = None):
    """The first string leaf, dict key included, that the rewrite would change."""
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
    # Scan every leaf: enum and const can hold any value, e.g. "enum": [["<s>"]] or "const": {"tag": "</think>"}, which must be reproduced exactly
    "response",
)


def _schema_roots(target):
    """The schema values of a tool declaration, or an empty list."""
    if not isinstance(target, dict):
        return []
    return [target[key] for key in _SCHEMA_ROOT_KEYS if isinstance(target.get(key), (dict, list))]


# "examples" holds instance samples, never subschemas, so do not descend into them.
_SCHEMA_INSTANCE_KEYS = frozenset({"examples", "example"})


def _unsafe_schema_identifier(value, markup = None):
    """Return the first schema identifier the rewrite would change, or None."""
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
                    # Every leaf, not just a top-level string: an enum entry or const can be any value, so "enum":
                    # [["<s>"]] and "const": {"tag": "</think>"} are literals the model must reproduce exactly.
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
    """The function name a ``tool_choice`` pins, or None when it pins nothing. OpenAI: ``{"type":
    "function", "function": {"name": ...}}``; Anthropic: ``{"type": "tool", "name": ...}``. The
    string forms pin no particular tool."""
    if not isinstance(tool_choice, dict):
        return None
    function = tool_choice.get("function")
    name = function.get("name") if isinstance(function, dict) else tool_choice.get("name")
    return name if isinstance(name, str) and name else None


def catalog_tool_names(tools) -> set:
    """Every ``function.name`` in a tool catalog, either nesting."""
    names = set()
    for tool in tools or []:
        if not isinstance(tool, dict):
            continue
        function = tool.get("function")
        # Read both function.name and the flat name, so no dropped tool escapes the catalog.
        nested = function.get("name") if isinstance(function, dict) else None
        for name in (nested, tool.get("name")):
            if isinstance(name, str):
                names.add(name)
    return names


def _tokenizer_strings(inner) -> Optional[list]:
    """Reads added tokens and the base vocabulary; chat sentinels can live only in the base vocabulary."""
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
    """The delimiter-shaped side of a tokenizer's vocabulary, or None."""
    inner = getattr(tokenizer, "tokenizer", tokenizer)
    return _tokenizer_strings(inner)


_RENDERER_PROBE_TURN = ({"role": "user", "content": "hi"},)
_RENDERER_PROBE_HISTORY = (
    {"role": "user", "content": "hi"},
    {"role": "assistant", "content": "a", "reasoning_content": "r"},
    {"role": "user", "content": "again"},
)


def renderer_reasoning_flags(target) -> Optional[dict]:
    """detect_reasoning_flags for a renderer with no template text, found by rendering since its
    signature may be ``**kwargs``; None when enable_thinking changes nothing."""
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
        flags["preserve_thinking_default"] = (
            render(_RENDERER_PROBE_HISTORY, enable_thinking = True) == kept
        )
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
    """Tool support of a renderer with no template text; only the XML call format the loop parses counts."""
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
    # Thoughts the renderer reads from the field; in content they render as a second think block.
    return {"supports_tools": True, "replays_reasoning_content": "probe_thought" in out}


def mapped_chat_template(model_info: dict, active_model_name):
    """Resolved on a copy, since get_chat_template mutates the tokenizer and other requests render it."""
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
            # Shallow copy: get_chat_template writes chat_template onto whatever it is given, and a
            # concurrent generation may be rendering with the shared object.
            try:
                probe = copy.copy(source)
            except Exception:
                probe = None
            if probe is None:
                return None  # cannot resolve safely; retry next turn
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
    """True when thinking changes the prompt, yet a reply after a tool result gets neither a thought
    opener nor the reply opening a user message gets: the template opens no thought there.
    ``render(messages, thinking, add_generation_prompt)`` returns the prompt or None; an
    unanswerable render reads as False."""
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
    # Thinking that changes nothing (always on, or absent) has nothing to lose.
    if question_on == prompts[_THOUGHT_PROBE_QUESTION, False]:
        return False
    if not question_on.startswith(bare):
        return False
    opener = question_on[len(bare) :]

    def _tail(thinking):
        prompt = prompts[_THOUGHT_PROBE_RESULT, thinking]
        return prompt[prompt.rindex(_THOUGHT_PROBE_RESULT) + len(_THOUGHT_PROBE_RESULT) :]

    tool_on = _tail(True)
    # Kept: a thought opened after the tool result, or the reply opened as after a question.
    return tool_on == _tail(False) and not tool_on.endswith(opener)


def _is_processor(obj) -> bool:
    """Processors do not switch to tool_use implicitly; they render default unless a template is named."""
    return getattr(obj, "tokenizer", None) is not None and callable(
        getattr(obj, "apply_chat_template", None)
    )


def chat_render_target(processor, tokenizer = None):
    """Object a render uses: the nested tokenizer if a processor cannot render a chat. Profiling must match it or it misses the tool_use template."""
    if processor is None:
        return tokenizer
    if (
        getattr(processor, "apply_chat_template", None) is None
        or getattr(processor, "chat_template", None) is None
    ):
        nested = getattr(processor, "tokenizer", None)
        return processor if nested is None else nested
    return processor


# Matches tool_calls access and role comparisons, not the bare word: a literal "{{ 'tool_calls are unsupported' }}" must not count as tool use
_TOOLS_VARIABLE = re.compile(r"\btools\b")
# Only what Jinja evaluates counts: "{{ 'no tools available' }}" is not a tools read.
_JINJA_CODE = re.compile(r"\{\{(.*?)\}\}|\{%(.*?)%\}", re.S)
# Per-quote and escape aware so a stray apostrophe cannot swallow the expression.
_JINJA_STRING = re.compile(r"'(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\"", re.S)


# Replayed tool_calls and tool outputs count as tool use without a tools read (DeepSeek-R1); this pattern keeps string literals as mapping keys.
_TOOL_TURN = re.compile(
    # message.tool_calls / message["tool_calls"] / "tool_calls" in message, and the role comparison a template uses to
    # render a tool result. Matching the bare word instead let "{{ 'tool_calls are unsupported' }}" count as taking
    # part in tool calling.
    r"\.tool_calls\b"
    r"|\[\s*['\"]tool_calls['\"]\s*\]"
    r"|['\"]tool_calls['\"]\s+in\b"
    r"|\btool_calls\s+in\b"
    # "message['role'] == 'tool'" as well as "message.role == 'tool'": the closing quote and bracket sit between the
    # name and the comparison.
    r"|role['\"\]\s]*==\s*['\"]tool['\"]"
    r"|['\"]tool['\"]\s*==[\s\['\"]*role"
)


def _jinja_code(body: str):
    """Yield only what Jinja evaluates: the inside of every {{ }} and {% %}."""
    for match in _JINJA_CODE.finditer(_JINJA_COMMENT.sub("", body)):
        yield match.group(1) or match.group(2) or ""


def _jinja_expression_spans(body: str) -> tuple:
    """The character ranges Jinja evaluates, with string literals taken back out. A "[" inside one
    of these is real indexing. Anywhere else, raw template text or inside a quoted literal the
    template prints, it is output the prompt will show."""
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
    """True when *index* falls inside one of *spans*."""
    return any(start <= index < end for start, end in spans)


_ENDRAW = re.compile(r"\{%-?\s*endraw\s*-?%\}")


def _evaluated_spans(template: str) -> tuple:
    """Walks blocks itself: the shared scanner stops at the first }}, so literal Jinja looks like code."""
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
            # An unterminated block is text, not code, so nothing in it is rewritten.
            break
        tag = template[index + 2 : cursor].strip().strip("-").strip()
        if closer == "%}" and tag == "raw":
            verbatim = True
        else:
            spans.extend(block)
        index = cursor + 2
    return tuple(spans)


_NUMERIC_MEMBER = re.compile(r"([A-Za-z_]\w*|\)|\])((?:\s*\.\s*\d+)+)")


# The GGUF copy has no generation prefix; the safetensors repo's ends with the bare model header.
_INKLING_EFFORT_MACRO = "emit_thinking_effort()"
_INKLING_HEADER_PREFIX = re.compile(
    r"\{%-?\s*if add_generation_prompt\s*-?%\}\s*\{\{-?\s*\""
    + re.escape(_INKLING_ROLE_OPEN)
    + r"\"\s*-?\}\}\s*\{%-?\s*endif\s*-?%\}\s*\Z"
)


def open_inkling_answer_without_thinking(template: Optional[str]) -> Optional[str]:
    """Inkling 2 Mini's template with the answer opened at effort "none", else None. Not with tools: the model then says it can call one instead of calling it."""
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
    """llama.cpp's Jinja rejects x.0 and silently disables object arguments; a chain is rewritten whole."""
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
    """True when *body* evaluates the ``tools`` variable, rather than printing the word."""
    return any(_TOOLS_VARIABLE.search(_JINJA_STRING.sub("", code)) for code in _jinja_code(body))


def _round_trips_tool_calls(body: str) -> bool:
    """True when *body* renders assistant tool calls or tool results."""
    return any(_TOOL_TURN.search(code) for code in _jinja_code(body))


def _template_reads_tools(
    value,
    tools,
    prefer_tool_use: bool = True,
    require_tools_variable: bool = False,
) -> bool:
    """Replayed tool calls count too, unless require_tools_variable is set: a round-trip-only template would promote calls for tools the model never saw."""
    bodies = _selected_template_strings_from_value(value, tools, prefer_tool_use = prefer_tool_use)
    if not bodies:
        # Unreadable, not proven silent: emptying the catalog would disable healing broadly.
        return True
    if require_tools_variable:
        return any(_reads_tools_variable(body) for body in bodies)
    return any(_reads_tools_variable(body) or _round_trips_tool_calls(body) for body in bodies)


def _accepts_tools_kwarg(target) -> bool:
    """False only when the signature provably rejects tools=. A probe render needs messages and could fail for unrelated reasons."""
    apply = getattr(target, "apply_chat_template", None)
    if apply is None:
        return True
    try:
        parameters = inspect.signature(apply).parameters
    except (TypeError, ValueError):
        return True  # not introspectable, so not proven to reject
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()):
        return True
    return "tools" in parameters


def _renders_tool_schema(
    target,
    template,
    tools,
    template_is_processor: bool = False,
) -> bool:
    """True unless the template provably cannot advertise tools. A processor gets the stricter test since its render has no native-template fallback."""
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
    """A tool must survive every render target, since MLX and transformers can pick different objects."""
    live = [target for target in targets if target is not None]
    if not live:
        # The parent-side mirror carries no tokenizer; a None target takes the curated sweep (#7066).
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
    """Keeps only tools that survive every template the request could render with; healers rely on this."""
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
    # A processor renders "default" with no native fallback, so a template ignoring tools advertises none.
    if (template_is_processor or _is_processor(tokenizer)) and not active_renders_tools:
        return _unadvertised()
    # Resolved, not read: the cache is still empty on the first request needing the fallback.
    native_tpl = resolve_native_chat_template(
        model_info or {}, active_model_name, (model_info or {}).get("hf_token")
    )
    # With no native template to fall back to, the no-tools prompt stands and the catalog must say so.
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
    """Downgrades forced tool_choice to auto only if the sanitizer removed that tool; unknown names stay."""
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
    """The catalog a local tool-loop turn renders: only the forced tool while one is pinned."""
    return forced_tool_catalog(tool_choice, tools) or tools


def _tokenizer_objects(tokenizer) -> tuple:
    """Return a processor/tokenizer and its distinct nested tokenizer."""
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
    """Return the named chat template matching HF's default selection rules."""
    tools = tools or None
    if isinstance(template, str):
        return (template,)
    # Hermes-3 ships the list form, which selects the same as the dict form.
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
    # ProcessorMixin.apply_chat_template uses "default" unless chat_template= names another.
    return _selected_template_strings_from_value(
        getattr(tokenizer, "chat_template", None),
        tools,
        prefer_tool_use = not _is_processor(tokenizer),
    )


def _detect_reasoning_channel_markers_from_templates(
    templates: tuple[str, ...],
) -> Optional[tuple[str, ...]]:
    """Return native reasoning markers only when a template emits them."""
    if any(opener in template for template in templates for opener in _GEMMA_TEMPLATE_OPENERS):
        return _GEMMA_THOUGHT_OPEN, _GEMMA_THOUGHT_CLOSE
    if any(_ATEM_TEMPLATE_OPENER in template for template in templates):
        return _ATEM_REASONING_RECIPIENT, _ATEM_REPLY_RECIPIENT
    if any(_INKLING_THOUGHT_OPEN in template for template in templates):
        return _INKLING_THOUGHT_OPEN, _INKLING_MESSAGE_END
    return None


def detect_reasoning_channel_markers(tokenizer, tools = None) -> Optional[tuple[str, ...]]:
    """Read from the chat template, not names or vocabulary: Gemma tokens alone do not mean a channel."""
    for obj in _tokenizer_objects(tokenizer):
        templates = _selected_chat_template_strings(obj, tools)
        if templates:
            return _detect_reasoning_channel_markers_from_templates(templates)
    return None


def detect_reasoning_channel_markers_from_template(
    template, tools = None
) -> Optional[tuple[str, ...]]:
    """Return native reasoning-channel markers from a raw template value."""
    return _detect_reasoning_channel_markers_from_templates(
        _selected_template_strings_from_value(template, tools)
    )


def detect_reasoning_channel_markers_from_model_info(
    tokenizer,
    model_info: Optional[dict] = None,
    tools = None,
) -> Optional[tuple[str, ...]]:
    """Return reasoning markers from the active or cached native template."""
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
    """Inkling's thought, and a Python renderer's, replays as a field; read the rendering template, not the cached native one an override hides."""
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


@dataclass(frozen = True)
class ChatTemplateRenderResult:
    """Prompt plus response-protocol metadata selected by the renderer."""

    prompt: str
    reasoning_channel_markers: Optional[tuple[str, ...]] = None
    # The native fallback can drop a tool the active profile kept.
    advertised_tools: Optional[list] = None


def _atem_header_can_extend(tail: str) -> bool:
    """Whether ``tail`` is a prefix of some recipient header."""
    for prefix in _ATEM_HEADER_PREFIXES:
        if prefix.startswith(tail):
            return True
        if tail.startswith(prefix):
            rest = tail[len(prefix) :]
            # A recipient name, optionally followed by a partial "<|message|>".
            if _ATEM_PARTIAL_TAIL_RE.fullmatch(rest):
                return True
    return False


def _split_partial_atem_header(text: str) -> tuple[str, str]:
    """Hold the longest suffix that may still become a recipient header."""
    for start in range(max(0, len(text) - _ATEM_HEADER_MAX_LEN), len(text)):
        if _atem_header_can_extend(text[start:]):
            return text[:start], text[start:]
    return text, ""


def _split_partial_marker(text: str, marker: str) -> tuple[str, str]:
    """Hold the longest suffix that may become ``marker`` in the next chunk."""
    for length in range(min(len(text), len(marker) - 1), 0, -1):
        if text.endswith(marker[:length]):
            return text[:-length], text[-length:]
    return text, ""


def _find_atem_block_end(text: str, start: int = 0) -> tuple[int, int]:
    """Earliest block terminator at or after start; callers pass the already-searched offset."""
    index, length = -1, 0
    for marker in _ATEM_BLOCK_ENDS:
        found = text.find(marker, start)
        if found >= 0 and (index < 0 or found < index):
            index, length = found, len(marker)
    return index, length


def _atem_partial_framing_len(text: str) -> int:
    """Length of the trailing fragment that can only be framing the model never finished: one
    opening with "<", or a bare first header that has reached its "<|message|>". "...auto=true"
    is still prose, so it stays."""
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
    """Header or block terminator may follow; a partial of either is held for the next chunk."""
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
    """JSON where it parses, otherwise the text as written (the grammar's ``allow_non_json``).
    Anything that will not re-serialize stays text: json.loads accepts NaN and the infinities,
    which RFC 8259 s6 does not, and 1e400 becomes inf without ever being one."""
    try:
        value = json.loads(raw)
        json.dumps(value, allow_nan = False)
    except (ValueError, RecursionError):
        return raw
    return value


def _atem_unfinished_tag(text: str) -> int:
    """Offset of the first ATEM tag the model had not finished writing, or -1. Only the last tag
    start can be unfinished, and it must match a tag name to a name boundary, so "<atem:invoker
    ..." stays the prose it is."""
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
    """Text around calls minus the envelope; whitespace is framing, and so is unfinished tail markup."""
    for tag in _ATEM_CALLS_ENVELOPE:
        segment = segment.replace(tag, "")
    if not complete:
        unfinished = _atem_unfinished_tag(segment)
        if unfinished >= 0:
            segment = segment[:unfinished]
    return segment if segment.strip() else ""


def _atem_block_pieces(block: str, *, complete: bool) -> Optional[list[tuple[bool, str]]]:
    """None when no call syntax: a block passed through unparsed would be shown as prose, not executed."""
    pieces: list[tuple[bool, str]] = []
    cursor = 0
    saw_call = False
    for opening in _ATEM_INVOKE_OPEN_RE.finditer(block):
        if opening.start() < cursor:
            continue  # an opener quoted inside a call already taken
        saw_call = True
        pieces.append((False, _atem_surrounding_text(block[cursor : opening.start()])))
        end = block.find(_ATEM_INVOKE_CLOSE, opening.end())
        if end < 0:
            return pieces  # the rest of the block is a call still being written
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
    """Incrementally convert one native reasoning channel to ``<think>``. The parser follows
    mlx-vlm's streaming boundary behavior but emits Unsloth's canonical text contract. Only the
    configured opening and closing markers are consumed; tool-call and other control markers
    remain available to downstream parsers."""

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
        # A prompt-supplied opener never reaches the stream, so <think> is owed to the first delta carrying text.
        self._pending_open = in_reasoning

    def feed(self, text: str) -> str:
        """Consume a raw text delta and return the stable canonical delta."""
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
        """Flush and close an open think block, including when a stop sequence cut the turn inside it."""
        output = self.drain()
        if self._in_reasoning:
            # Nothing generated: no block at all, rather than a close with no opener.
            if not self._pending_open:
                output += _THINK_CLOSE
            self._pending_open = False
            self._in_reasoning = False
            self._reasoning_done = True
        return output

    def drain(self) -> str:
        """Flush buffered literal text without synthesizing a closing tag."""
        output = self._buffer
        self._buffer = ""
        return output


class InklingMessageNormalizer:
    """Convert Inkling 2's ``[<|message_model|>][name]<|content_KIND|>body<|end_message|>`` messages: headers and
    text closers go, the first thought becomes ``<think>`` (later ones show as text), and a tool call keeps its
    opener and closer for the tool-call parser."""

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
        # [at, len] of each <think> written: the opener's offset in the output, then the body length.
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
                    # Only outside a string can the tail be the start of the closer.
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
        """Index of the closer outside the call's JSON strings, or -1."""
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
    """Convert a recipient-addressed reasoning protocol to ``<think>``.

    Muse Glimmer addresses every assistant block to a recipient: "self" carries reasoning, "user"
    the reply, any other name a tool call. Blocks repeat, so this tracks the recipient of each
    rather than one opener/closer pair. Generation resumes after the prompt's trailing
    ``<|start|>assistant``, so the first header arrives without that prefix. A tool-addressed block
    is held until it closes and then rewritten as a canonical ``<tool_call>``: no downstream parser
    recognizes the native form.
    """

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
        # Held tool block already searched for a terminator; each delta scans only new text.
        self._tool_scanned = 0

    def feed(self, text: str) -> str:
        """Consume the next slice of model output and return the text it settles."""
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
                    break  # a call is rewritten only once it is whole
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
                # Reply is content, and the turn may go on after it; follow it to its close.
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
                        break  # cannot tell "\r\n" from a lone "\r" yet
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

            # Whitespace between blocks is framing; stripped only while nothing was emitted since the last block, so off-protocol spaces survive chunking.
            if self._between_blocks:
                stripped = self._buffer.lstrip()
                if stripped != self._buffer:
                    self._buffer = stripped
                    if not self._buffer:
                        break

            match = _ATEM_HEADER_RE.search(self._buffer)
            block_end, end_len = _find_atem_block_end(self._buffer)
            if block_end >= 0 and (match is None or block_end < match.start()):
                # A terminator with no block open is framing: the streamer keeps special tokens, and
                # continue_final_message resumes inside a block.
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
                self._in_reply = not self._guided
                self._passthrough = self._guided
            else:
                output.append(self._buffer[: match.start()])
                self._tool_header = self._buffer[match.start() : match.end()]
                self._buffer = self._buffer[match.end() :]
        return "".join(output)

    def finish(self) -> str:
        """Flush a finished stream: close open reasoning and keep calls in unterminated blocks."""
        output = self._flush(keep_calls = True)
        if self._in_reasoning:
            output += _THINK_CLOSE
            self._in_reasoning = False
        return output

    def drain(self) -> str:
        """Flush buffered text without completing anything; a held-back tool call is dropped, never run."""
        return self._flush(keep_calls = False)

    def _flush(self, *, keep_calls: bool) -> str:
        output = self._buffer
        self._buffer = ""
        if self._tool_header is not None:
            # Unterminated: nothing complete to hand on; keep the model's text, drop the rest.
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
    """A normalized snapshot carrying ``thought_spans``, so a literal ``<think>`` in it is never read as one."""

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
        # The generation prompt ends at "<|start|>assistant", so the model always writes its own header.
        return RecipientChannelNormalizer(*markers, guided = guided)
    if tuple(markers) == (_INKLING_THOUGHT_OPEN, _INKLING_MESSAGE_END):
        return InklingMessageNormalizer(*markers, in_reasoning = in_reasoning, continued = continued)
    return ReasoningChannelNormalizer(*markers, in_reasoning = in_reasoning)


def prompt_opens_reasoning_channel(
    prompt: Optional[str],
    markers: Optional[tuple[str, str]],
    continued: bool = False,
) -> bool:
    """Only the tail counts, as history can hold the opener; a continued turn proves nothing about it."""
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
    """Normalize prefix-monotonic streams; read ended after, so stop-ended turns still close."""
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
    """Returns empty if </think> is special and stripped, unless preserves_think_close keeps it."""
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
    """Parses JSON-string tool arguments to dicts, since strict templates call .items() on them."""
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
    """Llama 3.x renders one call per message; split parallel calls into single-call messages."""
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

        # Tool results right after this message answer its calls.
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
    """Placeholder call before each tool result lacking one (gpt-oss refuses orphans). Fallback only:
    the model reads it. A text turn takes the calls, since a second assistant turn breaks alternation."""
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
    """The concrete spelling of each special-token variable a template may emit."""
    specials: dict = {}
    for name in _SPECIAL_TOKEN_VARIABLES:
        try:
            value = getattr(tokenizer, name, None)
        except Exception:
            # Raising properties are skipped on a partly loaded model; never a failed request.
            continue
        # AddedToken rather than str on some tokenizers, and its str() is the content.
        if value is not None and not isinstance(value, str):
            value = getattr(value, "content", None)
        if isinstance(value, str) and value:
            specials[name] = value
    return specials


_NATIVE_MARKUP_BY_TOKENIZER: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


def _template_key(template):
    """Hashable form of a template; a named-template dict is not."""
    if isinstance(template, str):
        return template
    try:
        return json.dumps(template, sort_keys = True, default = str)
    except (TypeError, ValueError):
        return repr(template)


def _cached_markup(store, tokenizer, key, build):
    """build() memoised per tokenizer under *key*, at most 4 keys each; unweakrefable tokenizers are not cached."""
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
    # Not len(): on a fast tokenizer it builds the whole vocabulary map, the cost this cache avoids.
    try:
        return (inner.vocab_size, len(getattr(inner, "added_tokens_decoder", None) or ()))
    except Exception:
        return None


def _native_markup_for_tokenizer(tokenizer, native_tpl, tools) -> Optional[ModelMarkup]:
    """Walks the whole vocabulary, so cached per tokenizer; tools matter only for truthiness."""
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
    """Profile tokenizer markers, cached per tokenizer; None when unreadable, so curated patterns apply."""
    if tokenizer is None:
        return None
    # Vision models: chat_template on the processor, vocabulary on the inner tokenizer.
    inner = getattr(tokenizer, "tokenizer", tokenizer)
    # An explicit template is what this request renders with; load-time profiling lagged it (#7066).
    if not template:
        template = getattr(tokenizer, "chat_template", None)
    if not template:
        template = getattr(inner, "chat_template", None)
    is_processor = _is_processor(tokenizer)
    # A processor always renders default, so tools do not change its profile or the cache key.
    selector = bool(tools) and not is_processor
    # ProcessorMixin.apply_chat_template does NOT switch to "tool_use" implicitly; it renders "default" unless
    # chat_template= names another. Profiling with the tokenizer rule left a processor's own default-template boundary
    # unswept while the render emitted it (#7066).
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
    """Plain text of a trailing assistant turn, else None; tool calls and images cannot resume."""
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
    """Return the trailing assistant field to resume, or None; prefer content over reasoning."""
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
    """Scans back for the newest user turn, even an empty one, so an older question is never resurrected."""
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
    """String content for a template that concatenates ``message['content']``: parts in order, an
    image as ``image_marker``, a clip as ``audio_marker``. None when a part has nowhere to go."""

    def typed(text):
        # The template never names the marker, so the sweep left a typed one; only images may mark.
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
    """Detect templates that embed the exact structured media object repr."""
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
    """Name why a VLM render is unusable, else None; both backends share this check."""
    if not isinstance(prompt, str) or not prompt.strip():
        return "an empty prompt"
    if prompt_serializes_structured_media(prompt, messages):
        return "serialized structured image content"
    return None


def messages_have_tool_history(messages) -> bool:
    """True when the conversation replays a tool call or a tool result."""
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
    """Alternating user/assistant text turns ending on the newest user; same-role: later kept.
    ``keep_reasoning`` carries an assistant turn's ``reasoning_content`` for templates that replay it."""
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
            # Kept even empty: an earlier recording or picture replays as a user turn with no text.
            # A reply cut inside its thought keeps that thought only between two user turns, which
            # would otherwise merge, never in place of the answer before it.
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
    """Join two user ``content`` values: strings with a blank line, else as concatenated parts.
    ``join_text_seam`` also joins text parts meeting at the seam, for templates that render parts bare."""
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
    """Merges adjacent user turns only, never assistant or tool; strict templates reject two in a row."""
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
    """Adjacent replies as one, and an empty question before a chat that opens with a reply. A reply whose
    calls wait for their results stays. Without ``into_calls`` an empty question parts a reply from calls."""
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
    """A short reply between a tool result and a user turn, and two user turns in a row as one."""
    out: list = []
    for message in messages:
        if message.get("role") == "user" and out and out[-1].get("role") == "tool":
            out.append({"role": "assistant", "content": "I have the result."})
        out.append(message)
    return coalesce_consecutive_user_turns(out, join_text_seam = True)


@functools.lru_cache(maxsize = 256)
def _template_takes(template: str, turns: tuple) -> Optional[bool]:
    """None when ``template`` refuses the turns, else whether it shows the text beside every call."""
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
    """Changes the turns only where ``template`` refuses them, so other chats pass unchanged."""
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
        # An empty list of calls is not a missing one: some templates only test that it is there.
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
    """Prepends the system prompt, adds media to the last user turn; other turns stay as sent."""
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
    # A clip is the question itself, so it opens a turn even with no text to go with it.
    if parts and (fallback_user_text or audio is not None):
        conversation.append(
            {"role": "user", "content": parts + [{"type": "text", "text": fallback_user_text}]}
        )
    return conversation


def render_advertising_tools(render, tools):
    """Compares two renders, since a template naming tools can drop the schema without raising. No-tools probe runs first so the last render is the real one."""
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
    """Merges into a resumed partial to keep role alternation and extra keys such as extra_content."""
    prev_text = trailing_assistant_text(conversation) if continue_final_message else None
    if prev_text is not None and isinstance(assistant_msg.get("content"), str):
        # Copy rather than mutate: the caller owns assistant_msg and may still read it.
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


def joined_to_partial(stream, messages: list, continue_final_message: bool):
    partial = trailing_assistant_text(messages) if continue_final_message else None
    # An indentation that is no multiple of four may be cut inside: the reply's space completes it.
    if not re.search(r"(?:\S |(?:\A|\n)(?: {4})+)\Z", partial or ""):
        yield from stream
        return
    with contextlib.closing(stream):
        for item in stream:
            row = isinstance(item, tuple)
            text = item[1] if row else item
            if type(text) is str and text[:1] == " " and not text[1:2].isspace():
                item = (item[0], text[1:]) if row else text[1:]
            yield item


def strip_open_reasoning_prefill(prefix: str) -> str:
    """Drops an unclosed think opener the prompt ends on, else a spliced answer resumes as reasoning; a bare think tag in an earlier turn is kept."""
    open_at = prefix.rfind(_THINK_OPEN)
    if open_at == -1 or open_at < prefix.rfind(_THINK_CLOSE):
        return prefix
    if prefix[open_at + len(_THINK_OPEN) :].strip():
        return prefix
    return prefix[:open_at]


class ThoughtUnresumableError(ValueError):
    """A trailing thought this model cannot reopen; the message is client-safe."""

    public = True
    openai_param = "continue_final_message"

    def __init__(self):
        super().__init__("This model cannot resume a response that stopped mid-thought. Use Retry.")


def template_resumes_thought(tokenizer, tools = None) -> bool:
    """Whether a thought can be reopened as ``<think>`` text (not native reasoning channels)."""
    if detect_reasoning_channel_markers(tokenizer, tools = tools) is not None:
        return False
    return any(
        _THINK_OPEN in template for template in _selected_chat_template_strings(tokenizer, tools)
    )


def splice_resumed_thought(prefix: str, thought: str) -> str:
    """Reopen thought; cut the template's open or empty reasoning prefill as llama-server does."""
    open_at = prefix.rfind(_THINK_OPEN)
    if open_at != -1 and prefix[open_at + len(_THINK_OPEN) :].strip() in ("", _THINK_CLOSE):
        prefix = prefix[:open_at]
    return f"{prefix}{_THINK_OPEN}{thought}"


def _keep_partial_ending(prompt: str, partial: str) -> str:
    """A template that trims its turns drops this whitespace, so the reply would write it a second time."""
    ending = partial[len(partial.rstrip()) :]
    return prompt if not ending or prompt[-1:].isspace() else f"{prompt}{ending}"


def render_prompt_with_boundary(
    processor,
    messages: list,
    continue_final_message: bool = False,
    tools: Optional[list] = None,
) -> str:
    """Processors lacking the kwarg get a manual splice, using the already-swept partial from messages."""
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
    """Gated on the markers of the loaded model, so another family sentinel is left alone."""
    markup = markup_for_tokenizer(tokenizer, tools)
    tools = neutralize_tool_descriptions(tools, None, markup)
    # Sanitizing can empty the catalog and flip the selector, so re-profile first.
    if bool(tools) != bool(markup and getattr(markup, "selected_with_tools", False)):
        markup = markup_for_tokenizer(tokenizer, tools)
    return neutralize_control_markup_in_messages(messages, None, markup), tools, markup


def fit_reasoning_kwargs(tokenizer, kwargs: dict) -> dict:
    """One render's kwargs as the template it selects reads them: thinking off sent as effort "none"
    where that is the template's only off switch, and an effort it does not list fitted to one it does."""
    if "enable_thinking" not in kwargs and "reasoning_effort" not in kwargs:
        return kwargs
    template = "\n".join(_selected_chat_template_strings(tokenizer, kwargs.get("tools")))
    if kwargs.get("enable_thinking") is False and "reasoning_effort" not in kwargs:
        from core.inference.llama_cpp import _thinking_off_effort

        # Swapped, not added: a processor rejecting enable_thinking would otherwise drop "none" with it.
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
        # None means the template's validator would likely reject the level, so leave it unset.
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
    """Richest kwargs first, one group dropped per TypeError; continue_final_message resumes partial turn.
    A template that cannot take part lists is retried on flattened content, media as the markers."""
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

    # A tools=-less retry selects "default", so its messages need that template's profile.
    _fallback_markup = _UNPARSED

    def _swept_for(kwargs: dict, msgs: list) -> list:
        nonlocal _fallback_markup
        if not tools or "tools" in kwargs:
            return msgs
        if _markup is None:
            return msgs  # already swept with the curated superset
        if _fallback_markup is _UNPARSED:
            _fallback_markup = markup_for_tokenizer(tokenizer, None)
        return neutralize_control_markup_in_messages(msgs, None, _fallback_markup)

    # Not continuable, empty partials too (matching render_prompt_with_boundary): a new turn.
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
        """For tokenizers predating ``continue_final_message`` (TypeError above). Prefix and partial
        come from the SAME swept copy: an attempt that drops the tools kwarg re-sweeps for the
        default template, whose markup would otherwise survive raw."""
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

    # mappings first because Qwen3.5 renders string arguments as an empty call instead of raising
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
        # Last and lazy: a history an earlier candidate renders never pays for the scan.
        repaired = _repair_orphan_tool_results(split)
        if repaired is not split:
            try:
                # Split again: gpt-oss renders only tool_calls[0] and names every later result after it.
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
    """Commit the consent scan just read for a Hub repo (its cached refs/main snapshot); None for local paths or no cache."""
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
    """Keeps a later trust_remote_code reload on the commit reviewed at load time, never the branch's current tip."""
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
    # Unknown commit: read only what is already cached rather than fetch new, unreviewed code.
    return {"local_files_only": True}


def resolve_native_chat_template(
    model_info: dict,
    active_model_name,
    hf_token = None,
):
    """Native chat template cached on model_info; None on failed fetch (retried), False if repo has none."""
    native_tpl = model_info.get("native_chat_template")
    if native_tpl is not None:
        return native_tpl
    # A LoRA adapter's native template lives on the base model, not the adapter id.
    template_source = model_info.get("base_model") or active_model_name
    if not template_source:
        return None
    # Reuse load-time trust_remote_code so a custom-code tokenizer repo can instantiate its class.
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
    """Renders with the native repo template; None unless it emits tools, since overrides drop tools."""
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
            # gate healing and execution on NATIVE: "default" can advertise tools dropped by "tool_use" (#7066).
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
    """Returns the prompt, native-rendered when an override drops tools; return_metadata adds markers."""
    live_markers = detect_reasoning_channel_markers(tokenizer, tools = tools)

    def _result(
        prompt: str,
        markers = live_markers,
        advertised = None,
    ):
        if return_metadata:
            if advertised is None and tools:
                # With *tools*, so the reported catalog is the one the render sanitized:
                # apply_chat_template_for_generation profiles with them, and omitting them here described a "default"
                # template the request never rendered (#7066).
                advertised = neutralize_tool_descriptions(
                    tools, None, markup_for_tokenizer(tokenizer, tools)
                )
            return ChatTemplateRenderResult(prompt, markers, advertised)
        return prompt

    if not tools:
        # Gemma 4 can emit native reasoning despite an override's marker-free prompt; keep
        # live-verified no-tools thinking, not cached native metadata for unrelated tool prompts.
        markers = live_markers
        if markers is None:
            markers = detect_reasoning_channel_markers_from_model_info(
                tokenizer, model_info, tools = None
            )
        return _result(formatted_prompt, markers)
    if apply_fn is None:
        apply_fn = apply_chat_template_for_generation
    # Assets live at <backend>/assets/chat_templates/; walk up three parents from this module to <backend>, as utils/inference/inference_config.py does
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
        return _result(formatted_prompt)  # template already emits the tools schema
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
