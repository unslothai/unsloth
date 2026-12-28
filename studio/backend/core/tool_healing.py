from __future__ import annotations

import bisect
import functools
import itertools
import json
import operator
import re
import sys

# Bare calls to these and mcp__* need a wrapper. Must cover _LOCAL_CODE_TOOLS.
EXECUTION_CLASS_TOOL_NAMES = frozenset(
    {"python", "terminal", "edit_file", "create_skill", "update_memory", "background_task"}
)
_MCP_TOOL_PREFIX = "mcp__"


def _normalized_tool_name(name) -> str:
    """Strip as the controller's executor does, so the guard checks the name that will run."""
    return str(name).strip() if isinstance(name, str) else ""


def _markerless_promotable(name, enabled_tool_names) -> bool:
    name = _normalized_tool_name(name)
    if not name:
        return False
    if name in EXECUTION_CLASS_TOOL_NAMES or name.startswith(_MCP_TOOL_PREFIX):
        return False
    return enabled_tool_names is None or name in enabled_tool_names


def _markerless_execution_class(name) -> bool:
    """Ignores enablement: what a body may contain must not vary."""
    name = _normalized_tool_name(name)
    return bool(name) and (name in EXECUTION_CLASS_TOOL_NAMES or name.startswith(_MCP_TOOL_PREFIX))


def _markerless_blocked_execution(name, enabled_tool_names) -> bool:
    return _markerless_execution_class(name) and (
        enabled_tool_names is None or name in enabled_tool_names
    )


# One nesting level only; deeper may leak markup.
_BRACKETED_JSON_ONE_LEVEL = r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}"

# Group 1 is the name; the lookbehind stops a v11 call-id reading as one.
_REHEARSAL_CLOSED_STRIP_RE = re.compile(
    r"(?<!\[CALL_ID\])\b([\w-]{1,128})\[ARGS\]\s*" + _BRACKETED_JSON_ONE_LEVEL, re.DOTALL
)
_REHEARSAL_TAIL_STRIP_RE = re.compile(
    r"(?<!\[CALL_ID\])\b([\w-]{1,128})\[ARGS\]\s*(?:\{.*)?$", re.DOTALL
)

_TC_JSON_CLOSED_PAT = re.compile(r"<tool_call>.*?</tool_call>", re.DOTALL)
_TC_GEMMA_CLOSED_PAT = re.compile(r"<\|tool_call>.*?<tool_call\|>", re.DOTALL)
_TC_FUNC_CLOSED_PAT = re.compile(r"<function=[\w.-]+>.*?</function>", re.DOTALL)
_TOOL_CLOSED_PATS = [
    _TC_JSON_CLOSED_PAT,
    _TC_GEMMA_CLOSED_PAT,
    re.compile(r"<tool_call\|>"),
    _TC_FUNC_CLOSED_PAT,
    # Mirror the parser regexes: tolerate whitespace and v11 [CALL_ID]/[ARGS] metadata.
    re.compile(
        r"\[TOOL_CALLS\]\s*[\w-]+(?:\[CALL_ID\][\w-]+)?(?:\[ARGS\])?\s*"
        + _BRACKETED_JSON_ONE_LEVEL,
        re.DOTALL,
    ),
    _REHEARSAL_CLOSED_STRIP_RE,
    # Drop the bare v11 [/TOOL_CALLS] closer the balanced scan leaves behind.
    re.compile(r"\[/TOOL_CALLS\]"),
]
# The rehearsal tail needs "{" or EOF so prose foo[ARGS] survives.
_TOOL_OPEN_XML_TAIL_PATS = [
    re.compile(r"<tool_call>.*$", re.DOTALL),
    re.compile(r"<\|tool_call>.*$", re.DOTALL),
    re.compile(r"<function=[\w-]+>.*$", re.DOTALL),
]
_TOOL_ALL_PATS = (
    _TOOL_CLOSED_PATS
    + _TOOL_OPEN_XML_TAIL_PATS
    + [
        re.compile(r"\[TOOL_CALLS\].*$", re.DOTALL),
        _REHEARSAL_TAIL_STRIP_RE,
    ]
)

_REHEARSAL_STRIP_PATS = frozenset({_REHEARSAL_CLOSED_STRIP_RE, _REHEARSAL_TAIL_STRIP_RE})

# Stripped before the Gemma helper so a quoted Gemma opener cannot truncate the block.
_TOOL_CLOSED_BLOCK_PATS = [_TC_JSON_CLOSED_PAT, _TC_FUNC_CLOSED_PAT]
# A lazy match rescans to EOF per opener when the close token is absent.
_PAT_REQUIRED_TOKEN = {
    # Callers bound at the last closer; a gap test for openers is quadratic.
    _TC_JSON_CLOSED_PAT: ("</tool_call>", "<tool_call>"),
    _TC_GEMMA_CLOSED_PAT: ("<tool_call|>", "<|tool_call>"),
    _TC_FUNC_CLOSED_PAT: ("</function>", "<function="),
    _REHEARSAL_CLOSED_STRIP_RE: "[ARGS]",
    _REHEARSAL_TAIL_STRIP_RE: "[ARGS]",
}


def strip_tool_patterns(text: str, patterns) -> str:
    for pat in patterns:
        required = _PAT_REQUIRED_TOKEN.get(pat)
        if isinstance(required, tuple):
            token, opener = required
            first_opener = text.find(opener)
            if first_opener < 0:
                continue
            last_close = text.rfind(token)
            if last_close < 0:
                continue
            scan_end = last_close + len(token)
            if scan_end == len(text):
                text = pat.sub("", text)
            else:
                text = pat.sub("", text[:scan_end]) + text[scan_end:]
        else:
            if required is not None and required not in text:
                continue
            text = pat.sub("", text)
    return text


def _rehearsal_strip(m, pat, text, spans, enabled_tool_names) -> str:
    """Never strip from inside the kept call args, or its tail is cut."""
    if _markerless_promotable(m.group(1), enabled_tool_names) and not _in_code(spans, m.start()):
        return ""
    # Lazy: scanning the whole body made long blocked streams quadratic.
    reh = _REHEARSAL_RE.search(text, m.start(), m.end())
    cached_body_end: list = []

    def body_end():
        if not cached_body_end:
            cached_body_end.append(
                _balanced_json_span(text, reh.end()) if reh is not None else None
            )
        return cached_body_end[0]

    pos = m.start()
    while True:
        nxt = pat.search(text, pos + 1)
        if nxt is None or nxt.start() >= m.end():
            return m.group(0)
        if (
            (body_end() is None or nxt.start() > body_end())
            and not _in_code(spans, nxt.start())
            and _markerless_promotable(nxt.group(1), enabled_tool_names)
        ):
            return m.group(0)[: nxt.start() - m.start()]
        pos = nxt.start()


def apply_tool_strip_patterns(
    text: str,
    patterns,
    enabled_tool_names = None,
) -> str:
    for pat in patterns:
        required = _PAT_REQUIRED_TOKEN.get(pat)
        scan_end = len(text)
        if isinstance(required, tuple):
            token, opener = required
            first_opener = text.find(opener)
            if first_opener < 0:
                continue
            last_close = text.rfind(token)
            if last_close < 0:
                continue
            scan_end = last_close + len(token)
        elif required is not None and required not in text:
            continue
        if pat in _REHEARSAL_STRIP_PATS:
            # Same two gates as _iter_bracket_spans, so unpromoted rehearsals stay visible.
            spans = _code_spans(text)
            _t = text
            text = pat.sub(lambda m: _rehearsal_strip(m, pat, _t, spans, enabled_tool_names), text)
        else:
            text = pat.sub("", text[:scan_end]) + text[scan_end:]
    return text


# TML Inkling marker: JSON uses "args", block closes with <|end_message|>.
_TC_JSON_START_RE = re.compile(r"(?:<tool_call>|<\|content_invoke_tool_json\|>)\s*\{")
_TC_GEMMA_START_RE = re.compile(r"<\|tool_call>\s*call\s*:\s*([\w.\-]+)\s*\{")
_TC_FUNC_START_RE = re.compile(r"<function=([\w-]+)>\s*")
_TC_END_TAG_RE = re.compile(r"</tool_call>|<\|end_message\|>")
_EXAMPLE_TAG_RE = re.compile(r"(<parameter=[\w-]+>)|(</parameter>)|(</function>)")
_EXAMPLE_CLOSE_RE = re.compile(r"\s*(?:</tool_call>|<\|end_message\|>)")
_SIMPLE_EXAMPLE_RE = re.compile(
    r"<function=[\w-]+>[^<]*(?:<parameter=[\w-]+>[^<]*</parameter>[^<]*)*</function>"
    r"(?:\s*(?:</tool_call>|<\|end_message\|>))?"
)
_CALL_CLOSE_RE = re.compile(r"</function>|</tool_call>|<\|end_message\|>")
_TC_GEMMA_END_TAG_RE = re.compile(r"<tool_call\|>")
_TC_FUNC_CLOSE_RE = re.compile(r"\s*</function>\s*$")
# Trailing class excludes newlines; _trim_param_value trims them.
_TC_PARAM_START_RE = re.compile(r"<parameter=([\w-]+)>[^\S\n]*")
_LINE_START_PARAM_RE = re.compile(r"^[ \t]*<parameter=", re.MULTILINE)
_match_start = re.Match.start
_GEMMA_QUOTE = '<|"|>'
_PARAM_CLOSE_TAG = "</parameter>"
_FUNC_CLOSE_TAG = "</function>"
_FUNC_CLOSE_TAG_RE = re.compile(re.escape(_FUNC_CLOSE_TAG))
_WRAP_OPEN_RE = re.compile(r"<tool_call>\s*$")
_WRAP_CLOSE_RE = re.compile(r"\s*</tool_call>")
# What may follow a value, and the ways a call's own tags get damaged.
_AFTER_VALUE = r"<parameter=[\w-]+>|</function>|</tool_call>|<\|end_message\|>|\Z"
_AFTER_VALUE_RE = re.compile(rf"\s*(?:{_AFTER_VALUE})")
_DAMAGED_CALL_RE = re.compile(
    rf"</parameter>\s*(?!\s|{_AFTER_VALUE})|<function=[\w-]+[ \t]*\n|<function=[\w-]+>\s*(?!\s|\{{|{_AFTER_VALUE})"
)
_CALL_OPEN_RE = re.compile(r"(<function=[\w-]+)(?:(>)|[ \t]*\n(?=<parameter=))")
_VALUE_OPEN_RE = re.compile(r"\s*<parameter=[\w-]+>")
_VALUE_OR_JSON_RE = re.compile(r"\s*(?:<parameter=[\w-]+>|\{)")
_VALUE_TAG_RE = re.compile(r"<parameter=[\w-]+>|</parameter>")
_BROKEN_OPEN_RE = re.compile(
    r"\s*(?:<parameter[ \t_<=]{0,3}(?=[A-Za-z][\w-]*>)|<?=(?=[A-Za-z][\w-]*>\s*[^<\s][^<\n]*\s*</parameter>)"
    r"|<parameter=(?=[A-Za-z][\w-]*[ \t]*\n(?!\s*</parameter>)))([\w-]+)[ \t]*[>\n]"
)
# Up to the next tag of the call, if that tag can follow the value.
_REST_RE = re.compile(
    rf"((?:(?!</?parameter>|<parameter=[\w-]+>|</?function[>=]|</?tool_call>).){{0,120}})"
    rf"(?:</parameter>(?=\s*(?:{_AFTER_VALUE}))|(?={_AFTER_VALUE}))",
    re.DOTALL,
)
_CALL_TAG_RE = re.compile(r"</?parameter>|<parameter=[\w-]+>|</?function[>=]|</?tool_call>")
# Tags of no document, so behind a value's close tag they are the call's own.
_REST_IS_MARKUP_RE = re.compile(
    r"\s*(?:[^\n<]{0,40}</?(?:param|function|tool|arg_|value|invoke)|</?[<?|=]|</\s|</?[a-z_]*\Z"
    r"|<?=[\w-]+(?:>|\s*\n)|[\s<>='/]*\Z|[^\n<]{0,40}\w>\W*(?:\n|\Z))"
)
_SCRAP_RE = re.compile(r"</?[\w-]+>?|[\w-]+>")
# The text ends inside the tag that opens the next value: cut, not damaged.
_CUT_OPEN_RE = re.compile(r"\s*<parameter[= ][^<>\n]*\Z")
# A comma not followed by a key is part of a bare Gemma value.
_GEMMA_NEXT_KEY_RE = re.compile(r'\s*(?:"[^"\\]*(?:\\.[^"\\]*)*"|[A-Za-z_][\w.\-]*)\s*:')

# A call inside a think block is a rehearsal; "$" accepts an unclosed block mid-stream.
_THINK_TAG_RE = re.compile(r"<think>.*?(?:</think>|$)|\[THINK\].*?(?:\[/THINK\]|$)", re.DOTALL)
# For prefilled-reasoning turns, where the template opens <think> in the prompt.
_THINK_OPEN_RE = re.compile(r"<think>|\[THINK\]")
_THINK_CLOSE_RE = re.compile(r"</think>|\[/THINK\]")

_MISTRAL_ARRAY_RE = re.compile(r"\[TOOL_CALLS\]\s*(?=\[)")

_MISTRAL_BRACKET_RE = re.compile(
    r"\[TOOL_CALLS\]\s*([\w-]+)(?:\[CALL_ID\][\w-]+)?(?:\[ARGS\])?\s*(?=\{)"
)

_REHEARSAL_RE = re.compile(r"(?<!\[CALL_ID\])\b([\w-]{1,128})\[ARGS\]\s*(?=\{)")

# Inline runs are enumerated, not backreferenced: (`+)..\1 backtracks catastrophically.
_CODE_SPAN_RE = re.compile(
    r"^[ \t]*(?:>[ \t]*)*(?:"
    r"(?P<bt>```+)[^`\n]*$.*?(?:^[ \t]*(?:>[ \t]*)*(?P=bt)`*[ \t\r]*$|\Z)"
    r"|(?P<tl>~~~+)[^\n]*$.*?(?:^[ \t]*(?:>[ \t]*)*(?P=tl)~*[ \t\r]*$|\Z))"
    r"|``(?:[^`]|`(?!`))*?``|`[^`\n]*`",
    re.DOTALL | re.MULTILINE,
)

# No lookahead past the closing backticks keeps matches stable.
_TAG_MENTION_RE = re.compile(
    r"(?<!`)(``?)[ \t]*("
    r"<(?!/?think(?:ing)?>)[^<>`\n]+>[\w.\-]*"
    r"|\[/?(?:TOOL_CALLS|ARGS|CALL_ID)\][\w.\-]*"
    r")[ \t]*\1"
)
# Only tool-call tags are returned; matches never cross a newline.
_TOOL_TAG_PREFIXES = (
    "<tool",
    "</tool",
    "<function",
    "</function",
    "<param",
    "</param",
    "<arg_",
    "</arg_",
    "<minimax:",
    "</minimax:",
    "<seed:",
    "</seed:",
    "<|",
    "<｜",
    "[",
)
_TOOL_TAG_HINT_RE = re.compile(
    r"</?(?:tool|function|param|arg_|minimax:|seed:)|<[|｜]|\[/?(?:TOOL_CALLS|ARGS|CALL_ID)\]"
)


def tag_mention_spans(text: str) -> list[tuple[int, int]]:
    if "`" not in text:
        return []
    spans = []
    line_end = 0
    for hint in _TOOL_TAG_HINT_RE.finditer(text):
        if hint.start() < line_end:
            continue
        line_start = text.rfind("\n", 0, hint.start()) + 1
        line_end = text.find("\n", hint.end())
        if line_end < 0:
            line_end = len(text)
        spans.extend(
            m.span(2)
            for m in _TAG_MENTION_RE.finditer(text, line_start, line_end)
            if m.group(2).startswith(_TOOL_TAG_PREFIXES)
        )
    if not spans:
        return spans
    # A mention inside a real call is its data; masking it would break mention protection.
    parts, prev = [], 0
    for start, end in spans:
        parts.append(text[prev:start])
        parts.append(" " * (end - start))
        prev = end
    parts.append(text[prev:])
    calls = _tool_call_markup_spans("".join(parts))
    if not calls:
        return spans
    return [s for s in spans if not any(cs <= s[0] < ce for cs, ce in calls)]


def in_tag_mention(spans, pos: int) -> bool:
    i = bisect.bisect_right(spans, (pos, float("inf"))) - 1
    return i >= 0 and spans[i][0] <= pos < spans[i][1]


# Above this size skip the balanced scan; the regex catch-all bounds pathological output.
_MAX_BRACKET_SCAN_CHARS = 1_000_000


def _balanced_json_span(text: str, start: int) -> int | None:
    if start >= len(text) or text[start] != "{":
        return None
    # Early exit: the streaming path rescans a growing body.
    if text.find("}", start) < 0:
        return None
    depth = 0
    in_string = False
    escape = False
    for j in range(start, len(text)):
        ch = text[j]
        if escape:
            escape = False
            continue
        if ch == "\\":
            escape = True
            continue
        if in_string:
            if ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return j
    return None


# Unrolled loops never backtrack here; possessive quantifiers need Python 3.11+.
_BRACE_SKIP_RE = re.compile(r'[^"{}]*')
_BRACE_SKIP_GEMMA_RE = re.compile(r'[^"{}<]*(?:<(?!\|"\|>)[^"{}<]*)*')
_JSON_STRING_BODY_RE = re.compile(r'[^"\\]*(?:\\.[^"\\]*)*', re.DOTALL)


def _balanced_brace_end(
    content: str,
    brace_start: int,
    *,
    gemma_quotes: bool = False,
) -> int | None:
    """Shared with core/inference/tool_call_parser.py."""
    if brace_start >= len(content) or content[brace_start] != "{":
        return None
    n = len(content)
    skip = _BRACE_SKIP_GEMMA_RE.match if gemma_quotes else _BRACE_SKIP_RE.match
    string_body = _JSON_STRING_BODY_RE.match
    depth = 0
    i = brace_start
    while i < n:
        i = skip(content, i).end()
        if i >= n:
            return None
        ch = content[i]
        if ch == "<":
            close = content.find(_GEMMA_QUOTE, i + len(_GEMMA_QUOTE))
            if close < 0:
                return None
            i = close + len(_GEMMA_QUOTE)
            continue
        if ch == '"':
            i = string_body(content, i + 1).end()
            if i >= n or content[i] != '"':
                return None
            i += 1
            continue
        if ch == "{":
            depth += 1
        else:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return None


def _balanced_bracket_end(
    src: str,
    start: int,
    *,
    braces_count: bool = True,
) -> int | None:
    """Braces count toward the depth, so a truncated object cannot close an array early."""
    if start >= len(src) or src[start] != "[":
        return None
    openers = "[{" if braces_count else "["
    closers = "]}" if braces_count else "]"
    depth = 0
    i = start
    in_string = False
    while i < len(src):
        ch = src[i]
        if in_string:
            if ch == "\\" and i + 1 < len(src):
                i += 2
                continue
            if ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch in openers:
            depth += 1
        elif ch in closers:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return None


_ARRAY_SKIP_RE = re.compile(r'[^"\[\]{}]*')
_OBJECT_SKIP_RE = re.compile(r'[^"{}\\]*')


def _span_ends(src: str, start: int, skip_re) -> dict[int, "int | None"]:
    """One pass answers every opener met, so repeated openers don't each rescan to EOF."""
    ends: dict[int, "int | None"] = {}
    stack: list[int] = []
    i, n = start, len(src)
    while (i := skip_re.match(src, i).end()) < n:
        ch = src[i]
        if ch == "\\":
            i += 1
        elif ch == '"':
            i = _JSON_STRING_BODY_RE.match(src, i + 1).end()
            if i >= n or src[i] != '"':
                break
        elif ch in "[{":
            stack.append(i)
        else:
            ends[stack.pop()] = i
            if not stack:
                return ends
        i += 1
    ends.update(dict.fromkeys(stack))
    return ends


def _decode_array_items(text: str, body_start: int, body_end: int):
    """json.loads rejects the comma-less {...}{...} form, so raw_decode each element."""
    decoder = json.JSONDecoder()
    objs: list = []
    ends: list[int] = []
    i = text.find("[", body_start)
    if i < 0:
        return objs, ends
    i += 1
    while i < body_end:
        while i < body_end and text[i] in " \t\r\n,":
            i += 1
        if i >= body_end or text[i] == "]":
            break
        try:
            obj, rel = decoder.raw_decode(text[i:body_end])
        except (json.JSONDecodeError, ValueError):
            break
        i += rel
        objs.append(obj)
        ends.append(i)
    return objs, ends


def _code_spans(text: str, start: int = 0) -> list[tuple[int, int]]:
    if "`" not in text and "~~~" not in text:
        return []
    return [m.span() for m in _CODE_SPAN_RE.finditer(text, start)]


def _in_code(spans, pos: int) -> bool:
    i = bisect.bisect_right(spans, (pos, pos)) - 1
    return i >= 0 and spans[i][0] <= pos < spans[i][1]


def _iter_bracket_spans(
    text: str,
    start: int = 0,
    enabled_tool_names = None,
):
    """Bare name[ARGS]{..} needs a promotable name outside code; [TOOL_CALLS] always counts."""
    n = len(text)
    specs = (
        ("array", _MISTRAL_ARRAY_RE),
        ("name", _MISTRAL_BRACKET_RE),
        ("rehearsal", _REHEARSAL_RE),
    )
    has_calls_tag = text.find("[TOOL_CALLS]", start) >= 0
    nexts = {
        "array": _MISTRAL_ARRAY_RE.search(text, start) if has_calls_tag else None,
        "name": _MISTRAL_BRACKET_RE.search(text, start) if has_calls_tag else None,
        "rehearsal": (
            _REHEARSAL_RE.search(text, start) if text.find("[ARGS]", start) >= 0 else None
        ),
    }
    if not any(nexts.values()):
        return
    last_brace_close = text.rfind("}")
    last_array_close = max(text.rfind("]"), last_brace_close)
    cursor = start
    arrays: dict = {}
    objects: dict = {}
    code_spans: list | None = None
    while cursor < n:
        for kind, rx in specs:
            m = nexts[kind]
            if m is not None and m.start() < cursor:
                nexts[kind] = rx.search(text, cursor)
        live = [(kind, m) for kind, m in nexts.items() if m is not None]
        if not live:
            return
        kind, m = min(live, key = lambda km: km[1].start())
        last_close = last_array_close if kind == "array" else last_brace_close
        if m.end() > last_close:
            # Keep other formats live, but skip a balanced scan to EOF per doomed opener.
            nexts[kind] = None
            cursor = m.end()
            continue
        ends, skip_re = (arrays, _ARRAY_SKIP_RE) if kind == "array" else (objects, _OBJECT_SKIP_RE)
        if m.end() not in ends:
            ends.update(_span_ends(text, m.end(), skip_re))
        end = ends[m.end()]
        if end is None:
            cursor = m.end()
            continue
        if kind == "rehearsal" and not _markerless_promotable(m.group(1), enabled_tool_names):
            cursor = end + 1
            continue
        if kind == "rehearsal":
            if code_spans is None:
                code_spans = _code_spans(text)
            if _in_code(code_spans, m.start()):
                cursor = end + 1
                continue
        yield (m.start(), end + 1, kind, m)
        cursor = end + 1


def _split_top_level_commas(src: str) -> list:
    parts: list[str] = []
    depth = 0
    in_string = False
    start = 0
    i = 0
    while i < len(src):
        ch = src[i]
        if in_string:
            if ch == "\\" and i + 1 < len(src):
                i += 2
                continue
            if ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch in "[{":
            depth += 1
        elif ch in "]}":
            depth -= 1
        elif ch == "," and depth == 0:
            parts.append(src[start:i])
            start = i + 1
        i += 1
    parts.append(src[start:])
    return parts


def _quote_gemma_array_elements(body: str) -> str:
    out: list[str] = []
    for element in _split_top_level_commas(body):
        stripped = element.strip()
        if not stripped or stripped[0] == '"':
            out.append(element)
            continue
        if stripped[0] == "{":
            out.append(_quote_gemma_object_keys(stripped))
            continue
        if stripped[0] == "[":
            inner_end = _balanced_bracket_end(stripped, 0)
            if inner_end == len(stripped) - 1:
                out.append("[" + _quote_gemma_array_elements(stripped[1:inner_end]) + "]")
            else:
                out.append(element)
            continue
        try:
            json.loads(stripped)
            out.append(element)
        except (json.JSONDecodeError, ValueError):
            out.append(json.dumps(stripped))
    return ",".join(out)


def _normalise_gemma_quoted_strings(src: str) -> str:
    parts: list[str] = []
    i = 0
    while i < len(src):
        if not src.startswith(_GEMMA_QUOTE, i):
            parts.append(src[i])
            i += 1
            continue
        end = src.find(_GEMMA_QUOTE, i + len(_GEMMA_QUOTE))
        if end < 0:
            parts.append(src[i:])
            break
        raw_value = src[i + len(_GEMMA_QUOTE) : end]
        parts.append(json.dumps(raw_value))
        i = end + len(_GEMMA_QUOTE)
    return "".join(parts)


def _quote_gemma_object_keys(src: str) -> str:
    parts: list[str] = []
    i = 0
    in_string = False
    while i < len(src):
        ch = src[i]
        if in_string:
            parts.append(ch)
            if ch == "\\" and i + 1 < len(src):
                parts.append(src[i + 1])
                i += 2
                continue
            if ch == '"':
                in_string = False
            i += 1
            continue
        if ch == '"':
            in_string = True
            parts.append(ch)
            i += 1
            continue
        if ch not in "{,":
            parts.append(ch)
            i += 1
            continue

        parts.append(ch)
        i += 1
        key_start = i
        while i < len(src) and src[i].isspace():
            i += 1
        key_name_start = i
        while i < len(src) and (src[i].isalnum() or src[i] in "_-."):
            i += 1
        key_name = src[key_name_start:i]
        colon_pos = i
        while colon_pos < len(src) and src[colon_pos].isspace():
            colon_pos += 1
        if key_name and colon_pos < len(src) and src[colon_pos] == ":":
            parts.append(src[key_start:key_name_start])
            parts.append(json.dumps(key_name))
            parts.append(src[i:colon_pos])
            parts.append(":")
            i = colon_pos + 1
            ws = i
            while i < len(src) and src[i].isspace():
                i += 1
            parts.append(src[ws:i])
            if i < len(src) and src[i] == "[":
                arr_end = _balanced_bracket_end(src, i)
                if arr_end is None:
                    parts.append(src[i:])
                    i = len(src)
                else:
                    parts.append("[" + _quote_gemma_array_elements(src[i + 1 : arr_end]) + "]")
                    i = arr_end + 1
            elif i < len(src) and src[i] not in '"{':
                v_start = i
                while i < len(src):
                    if src[i] == "}":
                        break
                    if src[i] == "," and _GEMMA_NEXT_KEY_RE.match(src, i + 1):
                        break
                    i += 1
                raw = src[v_start:i]
                try:
                    json.loads(raw.strip())
                    parts.append(raw)
                except (json.JSONDecodeError, ValueError):
                    # Empty ({k:}) becomes "" so json.loads sees {"k":""} and not invalid {"k":}.
                    parts.append(json.dumps(raw.strip()))
        else:
            parts.append(src[key_start:i])
    return "".join(parts)


def _gemma_arguments_to_json(args_src: str) -> dict:
    args_src = args_src.strip()
    if not args_src:
        return {}
    src = _normalise_gemma_quoted_strings(args_src)
    src = "{" + src + "}"
    src = _quote_gemma_object_keys(src)
    return json.loads(src)


def _inside_open_parameter(
    content: str,
    pos: int,
    *,
    param_start_re = None,
    param_closers = (_PARAM_CLOSE_TAG,),
    func_closers = (_FUNC_CLOSE_TAG,),
) -> bool:
    """Shared with tool_call_parser.py."""
    if param_start_re is None:
        param_start_re = _TC_PARAM_START_RE
    last_param_start = -1
    reverse_param_search = (
        param_start_re is _TC_PARAM_START_RE
        or param_start_re.pattern.startswith(r"<(?:parameter|param)")
    )
    if reverse_param_search:
        candidate = content.rfind("<param", 0, pos)
        while candidate >= 0:
            match = param_start_re.match(content, candidate, pos)
            if match is not None:
                last_param_start = candidate
                break
            candidate = content.rfind("<param", 0, candidate)
    else:
        for match in param_start_re.finditer(content, 0, pos):
            last_param_start = match.start()
    if last_param_start < 0:
        return False
    # The parameter's OWN close tag decides; bounded so an absent spelling skips the suffix scan.
    for tag in param_closers:
        found = content.find(tag, last_param_start, min(len(content), pos + len(tag)))
        if 0 <= found <= pos:
            return False
    if content.startswith("<param", last_param_start) and not content.startswith(
        "<parameter", last_param_start
    ):
        param_closers = tuple(reversed(param_closers))
    if any(content.find(tag, pos + 1) >= 0 for tag in param_closers):
        return True
    # With no parameter close anywhere, a later close and no close both mean still inside.
    for tag in func_closers:
        found = content.find(tag, last_param_start, min(len(content), pos + len(tag)))
        if 0 <= found <= pos:
            return False
    return True


# A few direct scans beat building an index on the per-token streaming strip.
_OPEN_PARAMETER_SCAN_LIMIT = 16


class _OpenParameterIndex:
    """Valid only for <parameter / <param openers."""

    __slots__ = (
        "_content",
        "_param_start_re",
        "_param_closer_tags",
        "_func_closer_tags",
        "_scans",
        "_param_starts",
        "_param_ends",
        "_param_closers",
        "_func_closers",
    )

    def __init__(
        self,
        content: str,
        *,
        param_start_re = None,
        param_closers = (_PARAM_CLOSE_TAG,),
        func_closers = (_FUNC_CLOSE_TAG,),
    ):
        self._content = content
        self._param_start_re = _TC_PARAM_START_RE if param_start_re is None else param_start_re
        self._param_closer_tags = param_closers
        self._func_closer_tags = func_closers
        self._scans = 0
        self._param_starts = None

    def _build(self) -> None:
        content = self._content
        starts = [m.start() for m in self._param_start_re.finditer(content)]
        self._param_starts = starts
        self._param_ends = [content.index(">", start) + 1 for start in starts]
        self._param_closers = self._positions(content, self._param_closer_tags)
        self._func_closers = self._positions(content, self._func_closer_tags)

    @staticmethod
    def _positions(content: str, tags) -> list[int]:
        found: list[int] = []
        for tag in tags:
            at = content.find(tag)
            while at >= 0:
                found.append(at)
                at = content.find(tag, at + 1)
        return sorted(found)

    def param_tags(self) -> tuple[list[int], list[int]]:
        assert self._param_start_re is _TC_PARAM_START_RE
        assert self._param_closer_tags == (_PARAM_CLOSE_TAG,)
        if self._param_starts is None:
            self._build()
        return self._param_closers, self._param_starts

    def inside(self, pos: int) -> bool:
        if self._param_starts is None:
            if self._scans < _OPEN_PARAMETER_SCAN_LIMIT:
                self._scans += 1
                return _inside_open_parameter(
                    self._content,
                    pos,
                    param_start_re = self._param_start_re,
                    param_closers = self._param_closer_tags,
                    func_closers = self._func_closer_tags,
                )
            self._build()
        idx = bisect.bisect_right(self._param_ends, pos) - 1
        if idx < 0:
            return False
        last = self._param_starts[idx]
        closers = self._param_closers
        i = bisect.bisect_left(closers, last)
        if i < len(closers) and closers[i] <= pos:
            return False
        if closers and closers[-1] > pos:
            return True
        closers = self._func_closers
        i = bisect.bisect_left(closers, last)
        return not (i < len(closers) and closers[i] <= pos)


class _Nesting:
    """Used only when a call's parameter tags balance; a tag at depth > 0 is then data."""

    __slots__ = ("_opens", "_closes")

    def __init__(self, opens: list, closes: list) -> None:
        self._opens = opens
        self._closes = closes

    @classmethod
    def of(cls, content: str, start: int, end: int):
        # If a closer separates every "<parameter=" pair, no value holds another opener.
        prev = content.find("<parameter=", start, end)
        if prev < 0:
            return None
        while True:
            nxt = content.find("<parameter=", prev + 1, end)
            if nxt < 0:
                return None
            if content.find(_PARAM_CLOSE_TAG, prev, nxt) < 0:
                break
            prev = nxt
        opens = list(map(_match_start, _TC_PARAM_START_RE.finditer(content, start, end)))
        if len(opens) < 2:
            return None
        closes = []
        at = content.find(_PARAM_CLOSE_TAG, start, end)
        while at >= 0:
            closes.append(at)
            at = content.find(_PARAM_CLOSE_TAG, at + 1, end)
        if len(closes) < len(opens):
            return None
        bl = bisect.bisect_left
        if all(bl(closes, a) != bl(closes, b) for a, b in zip(opens, opens[1:])):
            return None
        return cls(opens, closes)

    def _counts(self, positions: list) -> tuple:
        closes = map(functools.partial(bisect.bisect_left, self._closes), positions)
        opens = map(functools.partial(bisect.bisect_left, self._opens), positions)
        return closes, opens

    def deeper(self, positions: list) -> list:
        return list(map(operator.lt, *self._counts(positions)))

    def literal(self, positions: list, limit: int) -> list:
        """Per position: depth d > 0 and at least d closers in [pos, limit)."""
        limit_closes = bisect.bisect_left(self._closes, limit)
        return [c < o <= limit_closes for c, o in zip(*self._counts(positions))]


class _GapInside:
    """inside(pos) for increasing positions only; each gap is scanned once."""

    __slots__ = ("_content", "_inside", "_prev", "_prev_inside")

    def __init__(self, content: str, start: int, inside) -> None:
        self._content = content
        self._inside = inside
        self._prev = start
        self._prev_inside = False

    def __call__(self, pos: int) -> bool:
        content = self._content
        opener = content.rfind("<parameter=", self._prev, pos)
        if opener >= 0:
            closed = content.find(_PARAM_CLOSE_TAG, opener, pos) >= 0
        else:
            closed = self._prev_inside and content.find(_PARAM_CLOSE_TAG, self._prev, pos) >= 0
        result = not closed and self._inside(pos)
        self._prev, self._prev_inside = pos, result
        return result


# Forward-walk steps per text before value_closes_later builds its table (keeps parse linear).
_QUOTED_WALK_BUDGET = 16


class _QuotedTags:
    __slots__ = (
        "_content",
        "_index",
        "_inside",
        "_param_tags",
        "_walk_budget",
        "_closes_from",
        "_closes_until",
        "_balance",
        "_suffix_max",
        "_last_close",
        "_scanned_to",
        "example_starts",
        "example_ends",
        "unclosed",
        "call_closed",
    )

    @staticmethod
    def closed_before(content: str, lo: int, pos: int) -> bool:
        opener = content.rfind("<parameter=", lo, pos)
        return opener >= 0 and content.find(_PARAM_CLOSE_TAG, opener, pos) >= 0

    def __init__(self, content: str, index: _OpenParameterIndex) -> None:
        self._content = content
        self._index = index
        self._inside = index.inside
        self._param_tags = None
        self._walk_budget = _QUOTED_WALK_BUDGET
        # Positions in [from, until) are known to sit in a value that closes later.
        self._closes_from = self._closes_until = -1
        self._last_close = -1
        self._scanned_to = 0
        self.example_starts: list = []
        self.example_ends: list = []
        # Quoted openers whose value had not closed yet (mid-stream): the call cannot be complete.
        self.unclosed: list = []
        self.call_closed = False

    def _build(self) -> None:
        closes, opens = self._index.param_tags()
        tags = opens + closes
        tags.sort()
        close_at = set(closes)
        self._param_tags = tags
        self._balance = list(itertools.accumulate(1 if at in close_at else -1 for at in tags))
        suffix_max = list(itertools.accumulate(reversed(self._balance), max))
        suffix_max.reverse()
        self._suffix_max = suffix_max
        self._last_close = closes[-1] if closes else -1

    def value_closes_later(self, pos: int) -> bool:
        """A value open at pos closes later iff closers minus openers from pos ever goes positive."""
        if self._closes_from <= pos < self._closes_until:
            return True
        if self._param_tags is None:
            content = self._content
            at, level = pos, 0
            while self._walk_budget > 0:
                self._walk_budget -= 1
                close = content.find(_PARAM_CLOSE_TAG, at)
                if close < 0:
                    return False
                opener = _TC_PARAM_START_RE.search(content, at, close)
                if opener is None:
                    if level == 0:
                        self._closes_from, self._closes_until = pos, close
                        return True
                    level += 1
                    at = close + len(_PARAM_CLOSE_TAG)
                else:
                    level -= 1
                    at = opener.end()
            self._build()
        i = bisect.bisect_left(self._param_tags, pos)
        level = self._balance[i - 1] if i else 0
        return i < len(self._param_tags) and self._suffix_max[i] > level

    def in_example(self, pos: int) -> bool:
        i = bisect.bisect_right(self.example_starts, pos) - 1
        if i < 0:
            return False
        end = self.example_ends[i]
        if pos < end:
            return True
        tags = self._param_tags
        j = bisect.bisect_left(tags, end)
        return not (j < len(tags) and tags[j] < pos) and self._last_close > pos

    def _closes_call(self, cm) -> bool:
        if self.in_example(cm.start()):
            return False
        if not self._inside(cm.start()):
            return True
        return cm.group() != _FUNC_CLOSE_TAG and not self.value_closes_later(cm.start())

    def note_opener(self, start: int, scan_from: int) -> None:
        content = self._content
        ends = self.example_ends
        if ends and self.example_starts[-1] <= scan_from < ends[-1]:
            # Closers inside the last quoted example are its data, so none can end the call.
            scan_from = ends[-1]
        self.call_closed = any(
            map(self._closes_call, _CALL_CLOSE_RE.finditer(content, scan_from, start))
        )
        if self.call_closed:
            return
        if not self.value_closes_later(start):
            self.unclosed.append(start)
        elif not self.example_ends or start >= self.example_ends[-1]:
            self._add_example(start)

    def unclosed_within(self, lo: int, hi: int) -> bool:
        i = bisect.bisect_left(self.unclosed, lo)
        return i < len(self.unclosed) and self.unclosed[i] < hi

    def _add_example(self, start: int) -> None:
        if start < self._scanned_to:
            return
        if self._param_tags is None:
            self._build()
        content = self._content
        simple = _SIMPLE_EXAMPLE_RE.match(content, start)
        if simple is not None:
            self.example_starts.append(start)
            self.example_ends.append(simple.end())
            return
        depth = 0
        m = None
        for m in _EXAMPLE_TAG_RE.finditer(content, start):
            kind = m.lastindex
            if kind == 1:
                depth += 1
            elif kind == 2:
                if not depth:
                    break
                depth -= 1
            else:
                if not depth:
                    close = _EXAMPLE_CLOSE_RE.match(content, m.end())
                    self.example_starts.append(start)
                    self.example_ends.append(close.end() if close else m.end())
                    return
                break
        self._scanned_to = m.end() if m else len(content)


def _func_close_index(
    content: str,
    body_start: int,
    body: str,
    *,
    inside = None,
) -> int:
    """First close outside a parameter value; the last one would swallow prose after the call."""
    if inside is None:
        inside = lambda pos: _inside_open_parameter(content, pos)  # noqa: E731
    idx = body.find(_FUNC_CLOSE_TAG)
    while idx >= 0:
        if not inside(body_start + idx):
            return idx
        idx = body.find(_FUNC_CLOSE_TAG, idx + 1)
    return -1


def _strip_param_close(val: str, tags: tuple[str, ...] = (_PARAM_CLOSE_TAG,)) -> str:
    s = val.rstrip()
    for tag in tags:
        if s.endswith(tag):
            s = s[: -len(tag)]
            break
    else:
        return val
    body = s.rstrip()
    nl = s.rfind("\n", len(body))
    return s[: nl + 1] if nl >= 0 else body


def _trim_param_value(val: str) -> str:
    """Trims only the one wrapping newline; strip() would destroy code and diff indentation."""
    if val.startswith("\n"):
        val = val[1:]
    if val.endswith("\r\n"):
        val = val[:-2]
    elif val.endswith("\n"):
        val = val[:-1]
    return val


def _json_object_body(body: str) -> dict | None:
    """A heal of <function=NAME>{json}</function>, so Auto-Heal only."""
    if not body.lstrip().startswith("{"):
        return None
    try:
        value = json.loads(body)
    except (ValueError, RecursionError):
        return None
    return value if isinstance(value, dict) else None


def _marker_coverage(content: str, markers) -> list[tuple[int, int]]:
    """Unbalanced braces cover to EOF; a closeless balanced call covers only braces."""
    if not markers:
        return []
    n = len(content)
    brace_regions = sorted((s, be) for (s, be, _k, _m) in markers if be >= 0)
    brace_starts = []
    brace_max_ends = []
    if len(brace_regions) >= 8:
        brace_starts = [s for s, _be in brace_regions]
        max_end = -1
        for _s, be in brace_regions:
            max_end = max(max_end, be)
            brace_max_ends.append(max_end)
    events = []
    for idx, (_start, brace_end, _kind, _m) in enumerate(markers):
        if brace_end >= 0:
            events.append((brace_end, 0, _kind, idx))
    for kind, close_re in (("json", _TC_END_TAG_RE), ("gemma", _TC_GEMMA_END_TAG_RE)):
        for cm in close_re.finditer(content):
            # A close inside another call's braces is quoted data and must not pop an earlier marker.
            if brace_starts:
                region_idx = bisect.bisect_left(brace_starts, cm.start()) - 1
                inside_braces = region_idx >= 0 and cm.start() < brace_max_ends[region_idx]
            else:
                inside_braces = any(s < cm.start() < be for s, be in brace_regions)
            if inside_braces:
                continue
            events.append((cm.start(), 1, kind, cm.end()))
    events.sort(key = lambda e: (e[0], e[1]))
    waiting = {"json": [], "gemma": []}
    close_end_for: dict[int, int] = {}
    for _pos, order, kind, payload in events:
        if order == 0:
            waiting[kind].append(payload)
        elif waiting[kind]:
            close_end_for[waiting[kind].pop()] = payload
    coverage = []
    for idx, (start, brace_end, _kind, _m) in enumerate(markers):
        if brace_end < 0:
            coverage.append((start, n))
        elif idx in close_end_for:
            coverage.append((start, close_end_for[idx]))
        else:
            coverage.append((start, brace_end))
    return coverage


def _mend_call_tags(content: str) -> "tuple[str, list[tuple[int, int]], set[int]]":
    """Mends tags between a call's values, never a value. Also (new, old) positions where the text goes on, and
    the calls that hold markup nobody can read: those must not run."""
    moved: list[tuple[int, int]] = []
    unread: set[int] = set()
    if "<function=" not in content or _DAMAGED_CALL_RE.search(content) is None:
        return content, moved, unread
    out: list[str] = []
    done = length = 0

    def put(
        start: int,
        end: int,
        tag: str = "",
    ) -> int:
        nonlocal done, length
        out.extend((content[done:start], tag))
        length += start - done + len(tag)
        done = end
        moved.append((length, end))
        return end

    # Tags inside the arguments of a JSON or Gemma call are its data.
    covered = marker_coverage(content)
    ends = list(itertools.accumulate((end for _start, end in covered), max))
    pos = 0
    while (call := _CALL_OPEN_RE.search(content, pos)) is not None:
        held = bisect.bisect_right(covered, (call.start(), sys.maxsize)) - 1
        if held >= 0 and call.start() < ends[held]:
            pos = ends[held]
            continue
        at = call.end()
        opened = length + call.start() - done
        if not call.group(2):
            put(call.start(), at, call.group(1) + ">")
        # A call may hold its values as one JSON object.
        if not _VALUE_OR_JSON_RE.match(content, at) and not _BROKEN_OPEN_RE.match(content, at):
            first = _CALL_TAG_RE.search(content, at)
            if first is not None and first.group() == _PARAM_CLOSE_TAG:
                unread.add(opened)
        while True:
            opener = _VALUE_OPEN_RE.match(content, at)
            if opener is not None:
                at = opener.end()
            elif (opener := _BROKEN_OPEN_RE.match(content, at)) is not None:
                # A lost ">" leaves the value's own line break in the match.
                end = "" if opener.group().endswith(">") else "\n"
                at = put(at, opener.end(), f"<parameter={opener.group(1)}>{end}")
            else:
                break
            depth = 0
            closed = quotes = False
            for tag in _VALUE_TAG_RE.finditer(content, at):
                # A value that quotes calls keeps every tag it holds.
                quotes = quotes or content.find("<parameter", at, tag.start()) >= 0
                at = tag.end()
                if tag.group() != _PARAM_CLOSE_TAG:
                    depth += 1
                    quotes = True
                elif depth:
                    depth -= 1
                elif _AFTER_VALUE_RE.match(content, at):
                    closed = True
                # A close tag inside a line is the value's own text.
                elif quotes or not content[max(0, at - 200) : tag.start()].rstrip(" \t").endswith(
                    "\n"
                ):
                    continue
                elif _BROKEN_OPEN_RE.match(content, at):
                    closed = True
                else:
                    rest = _REST_RE.match(content, at)
                    words = rest.group(1) if rest else content[at : at + 200]
                    if not _REST_IS_MARKUP_RE.match(words) or _CUT_OPEN_RE.match(content, at):
                        continue
                    if rest is None or re.search(r"\w", _SCRAP_RE.sub("", words)):
                        unread.add(opened)
                        break
                    at = put(at, rest.end())
                    closed = True
                if closed:
                    break
            if not closed:
                break
        pos = max(at, call.end())
    out.append(content[done:])
    return "".join(out), moved, unread


def _unmoved(moved: list, pos: int) -> int:
    i = bisect.bisect_right(moved, (pos, sys.maxsize)) - 1
    return pos if i < 0 else moved[i][1] + pos - moved[i][0]


def _build_markers(content: str):
    """brace_end < 0 means unclosed."""
    markers = []
    candidates = []
    for start_re, gemma, kind in (
        (_TC_JSON_START_RE, False, "json"),
        (_TC_GEMMA_START_RE, True, "gemma"),
    ):
        for m in start_re.finditer(content):
            candidates.append((m, gemma, kind))
    many_candidates = len(candidates) > 1
    has_parameter = "<parameter=" in content if many_candidates else True
    last_brace = content.rfind("}") if many_candidates else None
    inside = _OpenParameterIndex(content).inside
    for m, gemma, kind in candidates:
        if has_parameter and inside(m.start()):
            continue
        brace_start = m.end() - 1
        brace_end = (
            _balanced_brace_end(content, brace_start, gemma_quotes = gemma)
            if last_brace is None or brace_start < last_brace
            else None
        )
        markers.append((m.start(), -1 if brace_end is None else brace_end, kind, m))
    markers.sort(key = lambda c: c[0])
    return markers


def marker_coverage(content: str) -> list[tuple[int, int]]:
    """Includes markers that failed to parse, so other parsers treat markup inside as data."""
    return _marker_coverage(content, _build_markers(content))


def _is_strict_json(text: str) -> bool:
    try:
        json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return False
    return True


def _glued_call_objects(content: str, pos: int, end: int):
    close_m = _TC_END_TAG_RE.search(content, pos, end)
    if close_m is None or close_m.end() != end:
        return None
    window = content[pos : close_m.start()]
    out = []
    i = 0
    n = len(window)
    while True:
        while i < n and window[i] in " \t\r\n":
            i += 1
        if i >= n:
            break
        if window[i] != "{":
            return None
        obj_end = _balanced_brace_end(window, i)
        if obj_end is None:
            return None
        try:
            obj = json.loads(window[i : obj_end + 1])
        except (json.JSONDecodeError, ValueError):
            return None
        if not isinstance(obj, dict):
            return None
        g_name = obj.get("name")
        g_args = obj.get("arguments") if "arguments" in obj else obj.get("parameters")
        if not isinstance(g_name, str) or not g_name or not isinstance(g_args, dict):
            return None
        out.append((pos + i, g_name, json.dumps(g_args)))
        i = obj_end + 1
    return out or None


def _relaxed_allowed_at(content: str, pos: int) -> bool:
    from core.inference.relaxed_json import relaxed_allowed_at  # noqa: PLC0415 -- cycle at import time
    return relaxed_allowed_at(content, pos)


def _relaxed_object_end(content: str, start: int):
    from core.inference.relaxed_json import relaxed_object_end  # noqa: PLC0415 -- cycle at import time
    return relaxed_object_end(content, start)


def _loads_wrapped_call(text: str, *, relaxed: bool = True) -> dict:
    """Near-JSON is read only when healing is on."""
    try:
        return json.loads(text)
    except (json.JSONDecodeError, ValueError):
        if not relaxed:
            raise
        from core.inference.relaxed_json import relaxed_json_object  # noqa: PLC0415 -- failure path only

        obj = relaxed_json_object(text)
        if obj is None:
            raise
        return obj


def parse_tool_calls_from_text(
    content: str,
    *,
    id_offset: int = 0,
    allow_incomplete: bool = True,
    enabled_tool_names = None,
    with_spans: bool = False,
    client_calls: bool = False,
    skip_unread: bool = True,
):
    """skip_unread: the caller asks for an unreadable call again; else it is read as well as it can be.

    Rehearsals in think blocks are skipped; the block stays so literal tags in args survive."""
    moved, unread = [], ()
    if allow_incomplete or client_calls:
        content, moved, unread = _mend_call_tags(content)
    _think_spans = _think_spans_outside_tool_markup(content)
    _think_starts = [s for s, _e in _think_spans]

    def _in_think(pos: int) -> bool:
        i = bisect.bisect_right(_think_starts, pos) - 1
        return i >= 0 and _think_spans[i][0] <= pos < _think_spans[i][1]

    tool_calls: list[dict] = []
    call_spans: list[tuple] = []
    # A marker inside another call's coverage, even an unparsed one, is data, not executed.
    parsed_items = []
    # Mask blocked markerless bodies here too: passthrough healing reaches this parser unmasked.
    try:
        from core.inference.tool_call_parser import _blocked_markerless_body_spans
        _blocked_spans = _blocked_markerless_body_spans(content, enabled_tool_names)
    except Exception:  # noqa: BLE001 -- no spans just means the old, unmasked behaviour
        _blocked_spans = []

    def _in_blocked(pos: int) -> bool:
        return any(begin <= pos < stop for begin, stop in _blocked_spans)

    markers = [
        mk for mk in _build_markers(content) if not _in_think(mk[0]) and not _in_blocked(mk[0])
    ]
    coverage = _marker_coverage(content, markers)
    covered_until = -1
    relaxed = allow_incomplete
    for idx, (start, brace_end, kind, m) in enumerate(markers):
        covered_by_earlier_marker = start < covered_until
        covered_until = max(covered_until, coverage[idx][1])
        if covered_by_earlier_marker:
            continue
        relaxed_end = None
        if relaxed and kind == "json" and not _relaxed_allowed_at(content, m.end() - 1):
            relaxed = False
        if relaxed and kind == "json":
            # JSON brace matching would end a single-quoted argument at a brace inside it.
            relaxed_end = _relaxed_object_end(content, m.end() - 1)
            if relaxed_end is None:
                relaxed = False
            elif relaxed_end != brace_end:
                brace_end = relaxed_end
            else:
                relaxed_end = None
        if brace_end < 0:
            continue
        if not allow_incomplete:
            tail = content[brace_end + 1 :].lstrip()
            close_re = _TC_END_TAG_RE if kind == "json" else _TC_GEMMA_END_TAG_RE
            if close_re.match(tail) is None and not (
                client_calls and kind == "json" and tail.startswith("{")
            ):
                continue
        try:
            if kind == "json":
                try:
                    obj = _loads_wrapped_call(content[m.end() - 1 : brace_end + 1], relaxed = relaxed)
                except ValueError:
                    if relaxed_end is not None:
                        relaxed = False
                    raise
                if relaxed_end is not None:
                    covered_until = max(covered_until, relaxed_end + 1)
                if (
                    client_calls
                    and obj.get("type", "function") == "function"
                    and isinstance(obj.get("function"), dict)
                    and obj.keys() <= {"type", "id", "index", "function"}
                ):
                    obj = obj["function"]
                name = obj.get("name", "")
                # Accept "parameters" (Llama-3.2) and "args" (TML Inkling) as aliases.
                arguments = obj.get("arguments")
                if arguments is None:
                    arguments = obj.get("parameters")
                if arguments is None:
                    arguments = obj.get("args", {})
                if isinstance(arguments, dict):
                    arguments = json.dumps(arguments)
                # Inkling echoes the bare tool name before the marker; strip it only at a message boundary.
                if (
                    isinstance(name, str)
                    and name
                    and content.startswith("<|content_invoke_tool_json|>", start)
                ):
                    head = content[: start - len(name)]
                    if content[:start].endswith(name) and (
                        not head or head.endswith(("<|message_model|>", "<|end_message|>"))
                    ):
                        start -= len(name)
                        if head.endswith("<|message_model|>"):
                            start -= len("<|message_model|>")
            else:
                name = m.group(1)
                arguments = json.dumps(_gemma_arguments_to_json(content[m.end() : brace_end]))
        except (json.JSONDecodeError, ValueError):
            continue
        span_end = brace_end + 1
        close_re = _TC_END_TAG_RE if kind == "json" else _TC_GEMMA_END_TAG_RE
        ws = len(content[span_end:]) - len(content[span_end:].lstrip())
        close_m = close_re.match(content, span_end + ws)
        if close_m:
            span_end = close_m.end()
        glued = None
        if (
            (allow_incomplete or client_calls)
            and kind == "json"
            and close_m is None
            and name
            and _is_strict_json(content[m.end() - 1 : brace_end + 1])
        ):
            glued = _glued_call_objects(content, span_end, coverage[idx][1])
        if glued:
            parsed_items.append((start, glued[0][0], name, arguments))
            for g_idx, (g_start, g_name, g_args) in enumerate(glued):
                g_end = glued[g_idx + 1][0] if g_idx + 1 < len(glued) else coverage[idx][1]
                parsed_items.append((g_start, g_end, g_name, g_args))
            continue
        if not allow_incomplete and close_m is None:
            continue
        parsed_items.append((start, span_end, name, arguments))

    index = _OpenParameterIndex(
        content,
        func_closers = (_FUNC_CLOSE_TAG, "</tool_call>", "<|end_message|>"),
    )
    inside = index.inside
    coverage_starts = [s for s, _e in coverage]
    coverage_max_ends = list(itertools.accumulate((e for _s, e in coverage), max))

    def _covered(pos: int) -> bool:
        i = bisect.bisect_right(coverage_starts, pos) - 1
        return i >= 0 and pos < coverage_max_ends[i]

    mention_spans = tag_mention_spans(content) if "<function" in content else []

    quoted = None
    func_starts = []
    open_scan = None
    for fm in _TC_FUNC_START_RE.finditer(content):
        pos = fm.start()
        if inside(pos) or (quoted is not None and quoted.in_example(pos)):
            if open_scan is not None:
                if quoted is None:
                    quoted = _QuotedTags(content, index)
                quoted.note_opener(pos, open_scan)
                open_scan = None if quoted.call_closed else pos
            continue
        if (
            # <function=NAME> alone in backticks names the format and is displayed, so it must not run.
            in_tag_mention(mention_spans, pos)
            or _in_think(pos)
            or _in_blocked(pos)
            or _covered(pos)
        ):
            continue
        func_starts.append(fm)
        open_scan = fm.end()
    for idx, fm in enumerate(func_starts):
        func_name = fm.group(1)
        body_start = fm.end()
        next_func = func_starts[idx + 1].start() if idx + 1 < len(func_starts) else len(content)
        nest = _Nesting.of(content, body_start, next_func)
        end_tag = _TC_END_TAG_RE.search(content, body_start, next_func)
        if not (
            end_tag is None
            or (
                quoted is None
                and nest is None
                and _QuotedTags.closed_before(content, body_start, end_tag.start())
            )
        ):
            end_tag = None
            gap_inside = _GapInside(content, body_start, inside)
            closers = _TC_END_TAG_RE.finditer(content, body_start, next_func)
            if nest is not None:
                closers = list(closers)
                literal = nest.literal(list(map(_match_start, closers)), next_func)
                closers = itertools.compress(closers, map(operator.not_, literal))
            for cm in closers:
                pos = cm.start()
                if quoted is not None and quoted.in_example(pos):
                    continue
                if gap_inside(pos):
                    if quoted is None:
                        quoted = _QuotedTags(content, index)
                    if quoted.value_closes_later(pos):
                        continue
                end_tag = cm
                break
        if end_tag:
            body_end = end_tag.start()
        else:
            body_end = len(content)
        body_end = min(body_end, next_func)
        body = content[body_start:body_end]
        func_inside = inside
        if quoted is not None:
            gap = _GapInside(content, body_start, inside)
            func_inside = (
                (lambda pos, q = quoted, g = gap: q.in_example(pos) or g(pos))
                if quoted.example_starts
                else gap
            )
        if nest is None:
            close_idx = _func_close_index(content, body_start, body, inside = func_inside)
        else:
            offsets = list(map(_match_start, _FUNC_CLOSE_TAG_RE.finditer(body)))
            literal = nest.literal([body_start + at for at in offsets], body_end)
            close_idx = next(
                (
                    at
                    for at, is_literal in zip(offsets, literal)
                    if not is_literal and not func_inside(body_start + at)
                ),
                -1,
            )
        if close_idx >= 0:
            span_end = body_start + close_idx + len(_FUNC_CLOSE_TAG)
            body = body[:close_idx]
            if (
                not allow_incomplete
                and quoted is not None
                and quoted.unclosed_within(body_start, span_end)
            ):
                continue
        elif not allow_incomplete:
            continue
        else:
            if body.rstrip().endswith(_FUNC_CLOSE_TAG):
                body = _TC_FUNC_CLOSE_RE.sub("", body)
            span_end = body_end

        arguments: dict = {}
        # Openers inside an open value are literal, unless line-start after a dropped </parameter>.
        param_starts = list(_TC_PARAM_START_RE.finditer(body))
        if (
            nest is None
            and (quoted is None or not quoted.example_starts)
            and (
                len(param_starts) < 2
                or all(
                    body.find(_PARAM_CLOSE_TAG, prev.end(), pm.start()) >= 0
                    for prev, pm in zip(param_starts, param_starts[1:])
                )
            )
        ):
            outer = param_starts
        else:
            body_inside = _OpenParameterIndex(body).inside
            in_example = quoted.in_example if quoted is not None and quoted.example_starts else None
            candidates = param_starts
            if nest is not None:
                starts = list(map(_match_start, param_starts))
                deeper = nest.deeper([body_start + at for at in starts])
                if any(deeper):
                    # A mid-line opener deeper than the call's own values is quoted; line-start ones stay peers.
                    line_starts = {
                        m.end() - len("<parameter=") for m in _LINE_START_PARAM_RE.finditer(body)
                    }
                    candidates = [
                        pm
                        for pm, at, deep in zip(param_starts, starts, deeper)
                        if not deep or at in line_starts
                    ]
            outer = [
                pm
                for pm in candidates
                if not (in_example is not None and in_example(body_start + pm.start()))
                and not body_inside(pm.start())
            ]
        if len(outer) < len(param_starts):
            outer_at = {pm.start() for pm in outer}
            inner_count = [0] * len(outer)
            line_start = [False] * len(outer)
            vidx = -1
            for pidx, pm in enumerate(param_starts):
                if pm.start() in outer_at:
                    vidx += 1
                    continue
                inner_count[vidx] += 1
                nl = body.rfind("\n", param_starts[pidx - 1].end(), pm.start())
                if nl >= 0 and not body[nl + 1 : pm.start()].strip(" \t"):
                    line_start[vidx] = True
            if not any(
                line_start[vidx]
                and inner_count[vidx]
                >= body.count(
                    _PARAM_CLOSE_TAG,
                    pm.end(),
                    outer[vidx + 1].start() if vidx + 1 < len(outer) else len(body),
                )
                for vidx, pm in enumerate(outer)
            ):
                param_starts = outer
        else:
            param_starts = outer
        if len(param_starts) == 1:
            pm = param_starts[0]
            val = body[pm.end() :]
            if not allow_incomplete:
                stripped_val = val.rstrip()
                if not stripped_val.endswith(_PARAM_CLOSE_TAG):
                    continue
                val = stripped_val[: -len(_PARAM_CLOSE_TAG)]
            else:
                val = _strip_param_close(val)
            arguments[pm.group(1)] = _trim_param_value(val)
        else:
            valid_params = True
            for pidx, pm in enumerate(param_starts):
                param_name = pm.group(1)
                val_start = pm.end()
                next_param = (
                    param_starts[pidx + 1].start() if pidx + 1 < len(param_starts) else len(body)
                )
                val = body[val_start:next_param]
                if not allow_incomplete:
                    stripped_val = val.rstrip()
                    if not stripped_val.endswith(_PARAM_CLOSE_TAG):
                        valid_params = False
                        break
                    val = stripped_val[: -len(_PARAM_CLOSE_TAG)]
                else:
                    val = _strip_param_close(val)
                arguments[param_name] = _trim_param_value(val)
            if not valid_params:
                continue
        if allow_incomplete and not param_starts:
            arguments = _json_object_body(body) or arguments

        span_start = fm.start()
        if skip_unread and span_start in unread:
            continue
        ws_start = span_start
        while ws_start > 0 and content[ws_start - 1].isspace():
            ws_start -= 1
        wrap_open = _WRAP_OPEN_RE.search(content, max(0, ws_start - len("<tool_call>")), span_start)
        wrap_close = _WRAP_CLOSE_RE.match(content, span_end)
        if wrap_open and wrap_close:
            span_start = wrap_open.start()
            span_end = wrap_close.end()
        parsed_items.append((span_start, span_end, func_name, json.dumps(arguments)))

    parsed_items.sort(key = lambda item: item[0])
    for start, span_end, name, arguments in parsed_items:
        tool_calls.append(
            {
                "id": f"call_{id_offset + len(tool_calls)}",
                "type": "function",
                "function": {"name": name, "arguments": arguments},
            }
        )
        call_spans.append((start, span_end))

    if not tool_calls:
        for start, end, kind, m in _iter_bracket_spans(
            content, enabled_tool_names = enabled_tool_names
        ):
            if _in_think(start) or _in_blocked(start):
                continue
            # Include a following v11 closer so with_spans consumers strip it too.
            closer = re.match(r"\s*\[/TOOL_CALLS\]", content[end:])
            region_end = end + closer.end() if closer else end
            if kind == "array":
                # Decode elements individually: Mistral/Ollama templates emit comma-less multi-call arrays.
                payload, item_ends = _decode_array_items(content, m.end(), end)
                if not payload:
                    continue
                # Tile so every byte belongs to exactly one span and promoted markup is stripped once.
                tile_start = start
                last_span_idx = -1
                for item_idx, item in enumerate(payload):
                    if not isinstance(item, dict) or "name" not in item:
                        continue
                    args = item.get("arguments", {})
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except (json.JSONDecodeError, ValueError):
                            pass
                    if not isinstance(args, (dict, str)):
                        # Non-object scalar becomes {}, as auto-heal would turn "null" into {"query":"null"}.
                        args = {}
                    tool_calls.append(
                        {
                            "id": f"call_{id_offset + len(tool_calls)}",
                            "type": "function",
                            "function": {
                                "name": item.get("name", ""),
                                # A bare string stays raw; json.dumps would double-encode it.
                                "arguments": args if isinstance(args, str) else json.dumps(args),
                            },
                        }
                    )
                    item_end = item_ends[item_idx] if item_idx < len(item_ends) else region_end
                    last_span_idx = len(call_spans)
                    call_spans.append((tile_start, item_end))
                    tile_start = item_end
                if last_span_idx >= 0:
                    tile_start, _tile_end = call_spans[last_span_idx]
                    call_spans[last_span_idx] = (tile_start, region_end)
            else:
                try:
                    payload = json.loads(content[m.end() : end])
                except (json.JSONDecodeError, ValueError):
                    continue
                if not isinstance(payload, dict):
                    continue
                tool_calls.append(
                    {
                        "id": f"call_{id_offset + len(tool_calls)}",
                        "type": "function",
                        "function": {
                            "name": m.group(1),
                            "arguments": json.dumps(payload),
                        },
                    }
                )
                call_spans.append((start, region_end))

    if with_spans:
        if moved:
            call_spans = [(_unmoved(moved, a), _unmoved(moved, b)) for a, b in call_spans]
        return tool_calls, call_spans
    return tool_calls


def _strip_bracket_tag_calls(text: str, enabled_tool_names = None) -> str:
    if len(text) > _MAX_BRACKET_SCAN_CHARS:
        return text
    out: list[str] = []
    cursor = 0
    for start, end, _kind, _m in _iter_bracket_spans(text, enabled_tool_names = enabled_tool_names):
        out.append(text[cursor:start])
        cursor = end
    out.append(text[cursor:])
    return "".join(out)


def _tool_call_markup_spans(text: str) -> list[tuple[int, int]]:
    """Includes an unclosed XML call's open-ended span, so its markup does not leak."""
    spans = []
    for pat in _TOOL_CLOSED_PATS:
        required = _PAT_REQUIRED_TOKEN.get(pat)
        scan_end = len(text)
        if isinstance(required, tuple):
            token, opener = required
            first_opener = text.find(opener)
            if first_opener < 0:
                continue
            last_close = text.rfind(token)
            if last_close < 0:
                continue
            scan_end = last_close + len(token)
        elif required is not None and required not in text:
            continue
        spans.extend(m.span() for m in pat.finditer(text, 0, scan_end))
    spans.extend((start, end) for start, end, _kind, _m in _iter_bracket_spans(text))
    if "<minimax:tool_call>" in text:
        # A quoted closer cannot end the span; lazy import, as that module imports this one.
        from core.inference.tool_call_parser import _minimax_block_spans
        spans.extend((start, end) for start, end, _closed in _minimax_block_spans(text))
    if "<|tool_call_start|>" in text:
        # LFM blocks close outside quoted arguments, so a think tag in a value stays data.
        from core.inference.tool_call_parser import _lfm_block_spans
        spans.extend((start, end) for start, end, _closed in _lfm_block_spans(text))
    for pat in _TOOL_OPEN_XML_TAIL_PATS:
        for m in pat.finditer(text):
            if not any(s <= m.start() < e for s, e in spans):
                spans.append(m.span())
    return spans


def _remember_last(fn):
    last = None

    @functools.wraps(fn)
    def wrapper(text, *args, **kwargs):
        nonlocal last
        if kwargs or not all(a is None or isinstance(a, (set, frozenset)) for a in args):
            return fn(text, *args, **kwargs)
        key = tuple(None if a is None else frozenset(a) for a in args)
        hit = last
        if hit is not None and hit[0] is text and hit[1] == key:
            return list(hit[2])
        result = fn(text, *args)
        last = (text, key, result)
        return list(result)

    return wrapper


@_remember_last
def _think_spans_outside_tool_markup(text: str) -> list[tuple[int, int]]:
    """A think tag opening inside a tool-call span is argument data, not a reasoning block."""
    has_open = "<think>" in text or "[THINK]" in text
    has_close = "</think>" in text or "[/THINK]" in text
    if not has_open and not has_close:
        return []
    call_spans = _tool_call_markup_spans(text)
    merged: list[list[int]] = []
    for cs, ce in sorted(call_spans):
        if merged and cs <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], ce)
        else:
            merged.append([cs, ce])
    starts = [cs for cs, _ in merged]

    def _call_end(pos: int) -> int:
        i = bisect.bisect_right(starts, pos) - 1
        return merged[i][1] if i >= 0 and pos < merged[i][1] else -1

    next_at: dict[str, int] = {}
    # Unclosed: end where _THINK_TAG_RE's $ does, before a final newline.
    unclosed_end = len(text) - text.endswith("\n")

    def _span_end(opener) -> int:
        close_tag = "</think>" if text[opener.start()] == "<" else "[/THINK]"
        # Queries per tag only move forward, so a cached hit at or past start is still the next one.
        at = next_at.get(close_tag, -2)
        if at != -1 and at < opener.end():
            at = text.find(close_tag, opener.end())
            next_at[close_tag] = at
        return at + len(close_tag) if at != -1 else unclosed_end

    tail_table: list[list[int]] = []

    def _unopened_call_close(start: int) -> int:
        # First call closer at or after start with no call opener between: an argument tail ends there.
        if not tail_table:
            closers = ("</tool_call>", "<tool_call|>", "</function>")
            tags = []
            for token in ("<tool_call>", "<|tool_call>", "<function=") + closers:
                at = text.find(token)
                while at != -1:
                    tags.append((at, token in closers))
                    at = text.find(token, at + len(token))
            tags.sort()
            answers = [-1] * len(tags)
            unmatched: list[int] = []
            for k in range(len(tags) - 1, -1, -1):
                if tags[k][1]:
                    unmatched.append(tags[k][0])
                elif unmatched:
                    unmatched.pop()
                answers[k] = unmatched[-1] if unmatched else -1
            tail_table.extend(([at for at, _ in tags], answers))
        k = bisect.bisect_left(tail_table[0], start)
        return tail_table[1][k] if k < len(tail_table[1]) else -1

    think_spans: list[tuple[int, int]] = []
    # Openers in a region _THINK_TAG_RE would drop may be argument text past a quoted closer.
    suspect_until = -1
    first_suspect = -1
    if has_open:
        if not merged:
            think_spans = [m.span() for m in _THINK_TAG_RE.finditer(text)]
        else:
            pos = 0
            while (opener := _THINK_OPEN_RE.search(text, pos)) is not None:
                start = opener.start()
                call_end = _call_end(start)
                if call_end != -1:
                    if start >= suspect_until:
                        suspect_until = _span_end(opener)
                        if first_suspect == -1:
                            first_suspect = start
                    pos = min(call_end, max(suspect_until, opener.end()))
                    continue
                # Step past only this opener: the closer found may lie beyond a later, real reasoning block.
                if start < suspect_until and _unopened_call_close(opener.end()) != -1:
                    pos = opener.end()
                    continue
                pos = _span_end(opener)
                think_spans.append((start, pos))

    # Prefilled reasoning: the template opens <think> in the prompt, so skip calls before its close.
    if has_close and merged:
        close = _THINK_CLOSE_RE.search(text)
        if (
            close is not None
            and merged[-1][0] >= close.end()
            and (not think_spans or close.start() < think_spans[0][0])
            and _call_end(close.start()) == -1
            # Output that opens with a call did not start inside reasoning.
            and _call_end(0) == -1
            and not (-1 < first_suspect < close.start() and _unopened_call_close(close.end()) != -1)
        ):
            think_spans = [(0, close.end())] + think_spans
    return think_spans


def strip_outside_think(text: str, strip_segment) -> str:
    think_spans = _think_spans_outside_tool_markup(text)
    if not think_spans:
        return strip_segment(text, True)
    pieces: list[str] = []
    prev = 0
    for s, e in think_spans:
        pieces.append(strip_segment(text[prev:s], False))
        pieces.append(text[s:e])
        prev = e
    pieces.append(strip_segment(text[prev:], True))
    return "".join(pieces)


def _strip_gemma_native_spans(text: str, *, final: bool) -> str:
    """An incomplete span is dropped to EOF when final, else kept."""
    out: list[str] = []
    cursor = 0
    for match in _TC_GEMMA_START_RE.finditer(text):
        start = match.start()
        if start < cursor:
            continue
        brace_end = _balanced_brace_end(text, match.end() - 1, gemma_quotes = True)
        if brace_end is None:
            if final:
                out.append(text[cursor:start])
                cursor = len(text)
            break
        close = _TC_GEMMA_END_TAG_RE.search(text, brace_end + 1)
        if close is None:
            if final:
                out.append(text[cursor:start])
                cursor = len(text)
            break
        out.append(text[cursor:start])
        cursor = close.end()
    out.append(text[cursor:])
    return "".join(out)


def _gemma_span_ranges(text: str) -> list:
    ranges: list[tuple] = []
    cursor = 0
    for match in _TC_GEMMA_START_RE.finditer(text):
        start = match.start()
        if start < cursor:
            continue
        brace_end = _balanced_brace_end(text, match.end() - 1, gemma_quotes = True)
        if brace_end is None:
            break
        close = _TC_GEMMA_END_TAG_RE.search(text, brace_end + 1)
        if close is None:
            break
        ranges.append((start, close.end()))
        cursor = close.end()
    return ranges


def _strip_closed_blocks_outside_gemma(text: str) -> str:
    """Skips matches starting inside a Gemma span: deleting across its boundary mangles the close."""
    ranges = _gemma_span_ranges(text)
    if not ranges:
        return strip_tool_patterns(text, _TOOL_CLOSED_BLOCK_PATS)
    for pat in _TOOL_CLOSED_BLOCK_PATS:
        required = _PAT_REQUIRED_TOKEN.get(pat)
        scan_end = len(text)
        if isinstance(required, tuple):
            token, opener = required
            first_opener = text.find(opener)
            if first_opener < 0:
                continue
            last_close = text.rfind(token)
            if last_close < 0:
                continue
            scan_end = last_close + len(token)
        elif required is not None and required not in text:
            continue
        out: list[str] = []
        pos = 0
        while True:
            m = pat.search(text, pos, scan_end)
            if m is None:
                out.append(text[pos:])
                break
            covering = next((r for r in ranges if r[0] <= m.start() < r[1]), None)
            if covering is not None:
                out.append(text[pos : covering[1]])
                pos = covering[1]
                continue
            out.append(text[pos : m.start()])
            pos = m.end()
        new_text = "".join(out)
        if new_text != text:
            text = new_text
            ranges = _gemma_span_ranges(text)
    return text


def _strip_markup_segment(
    text: str,
    *,
    final: bool,
    enabled_tool_names = None,
) -> str:
    # Order matters: bracket-tag scan, then quote-aware Gemma passes, then the regex sweeps.
    text = _strip_bracket_tag_calls(text, enabled_tool_names = enabled_tool_names)
    text = _strip_closed_blocks_outside_gemma(text)
    text = _strip_gemma_native_spans(text, final = final)
    patterns = _TOOL_ALL_PATS if final else _TOOL_CLOSED_PATS
    return apply_tool_strip_patterns(text, patterns, enabled_tool_names = enabled_tool_names)


def strip_tool_call_markup(
    text: str,
    *,
    final: bool = False,
    enabled_tool_names = None,
) -> str:
    """final=True also strips trailing incomplete blocks and whitespace."""
    result = strip_outside_think(
        text,
        lambda seg, is_last: _strip_markup_segment(
            seg, final = final and is_last, enabled_tool_names = enabled_tool_names
        ),
    )
    return result.strip() if final else result
