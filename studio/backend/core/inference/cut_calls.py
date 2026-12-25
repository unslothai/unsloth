# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A tool call the window cut off: the model goes on where it stopped (``open_call``). Where it cannot,
the call does not run, and its result says so and where its text is saved (``cut_turn``)."""

from __future__ import annotations

import ast
import json
import re
from contextlib import ExitStack, contextmanager
from itertools import takewhile
from typing import Callable, Iterator, NamedTuple, Optional

_HEAD_CHARS = 240
_TAIL_CHARS = 480
_TAIL_LINES = 8
_LINES_AGAIN = 3
# How much text has to stand there again, to be a circle and no table or list, or before a new start,
# to be no short example that is shown twice.
_CIRCLE_CHARS = 2_400
# Cut between two values, a call is taken back over at most this many quotes: `", "key": "`.
_QUOTES_BACK = 6
# A save is worth a file only when the two ends shown do not already cover it.
_WHOLE_CHARS = 640
_NOT_RUN = "This call did not run: "
_CUT_OFF = "the context window was full before it was completely written, so it was cut off."
_BEGAN_AGAIN = "its text had begun again from the top when the context window was full."
_WENT_ROUND = "it was writing the same part over and over when the context window was full."
_SIBLING = "another call in the same reply was cut off when the context window was full."
_FOLDED = "  […{} lines…]"
_FOLD_WRITTEN = re.compile(r"\s\s\[(?:…|\\u2026)\d+ lines(?:…|\\u2026)\]")
# A function without a body before the next one, as an outline has them and no program does.
_HEAD_ALONE = re.compile(r'(?<=\\n)(?:def|class) (?:[^\\"]|\\[^n])*:\\n(?=(?:def|class) )')
# A line of a command that opens a file or script of its own: `cat > a.py <<'EOF'`.
_HEREDOC = re.compile(r"(?!.* = )\S.*<<-?\s*['\"\\]?[A-Za-z_]")
# Two parts of one program can share these, unlike the lines that define something.
_FLOW = re.compile(
    r"(?:async |\}\s*)?"
    r"(?:for|if|elif|else|while|until|with|try|except|catch|finally|switch|case|match|select)\b"
)
# Written once more, the block of such a line may be worded differently; any other has to be the same.
_DEFINES = re.compile(
    r"(?:(?:export|default|declare|public|abstract|async|pub) )*"
    r"(?:def|class|function|func|fn|const|let|var|struct|interface|enum|trait|impl)\b"
)
# Where a line starts in the text of a JSON string: behind a break, or with the string.
_LINE_START = re.compile(r'(?<!\\)(?:\\\\)*(?:\\n|")')
_DANGLING_ESCAPE = re.compile(r"(?<!\\)(?:\\\\)*(\\(?:u[0-9a-fA-F]{0,3})?)\Z")
# The text of a JSON string without the white space, or the first half of a character pair, at its end.
_AT_REST = re.compile(
    r"(?:(?:\s|\\[nrt])*(?:[^\\\s]|\\(?![nrt]|u[0-9a-fA-F]{0,3}\Z"
    r"|u[dD][89abAB]\w\w(?:\s|\\[nrt])*(?:\\\w{0,4})?\Z).))*",
    re.DOTALL,
)
_TEXT_HERE = "@@cut-reply-text@@"
_CUT_HERE = "@@cut-reply-ends@@"


class CutTurn(NamedTuple):
    calls: list[dict]
    results: list[dict]


class BeforeRepeat(NamedTuple):
    text: str
    what: str
    then: str


class OpenReply(NamedTuple):
    """A cut reply the next request goes on with, and what the cards in the chat show of it."""

    message: dict = {}
    calls: list[dict] = []
    text: str = ""
    thought: str = ""
    cards: dict[str, str] = {}
    streamed: frozenset[str] = frozenset()
    shown_ahead: str = ""

    def __bool__(self) -> bool:
        return bool(self.calls)

    @property
    def size(self) -> int:
        return sum(len(self.message.get(key) or "") for key in ("content", "reasoning_content"))


def _without_dangling_escape(raw: str) -> str:
    end = _DANGLING_ESCAPE.search(raw)
    return raw[: end.start(1)] if end else raw


def _parsed(raw: str) -> Optional[dict]:
    from core.inference.tool_loop_controller import _repair_json_value
    value = _repair_json_value(_without_dangling_escape(raw))
    return value if isinstance(value, dict) else None


def _strings(value) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        value = list(value.values())
    return [text for item in value for text in _strings(item)] if isinstance(value, list) else []


def _last_string(raw: str) -> str:
    return next(reversed(_strings(_parsed(raw))), "")


def _with_strings(value, texts: Iterator[str]):
    """The same value with ``texts`` for its strings, in the order ``_strings`` gives them."""
    if isinstance(value, str):
        return next(texts)
    if isinstance(value, dict):
        return {key: _with_strings(item, texts) for key, item in value.items()}
    return [_with_strings(item, texts) for item in value] if isinstance(value, list) else value


def _at_rest(raw: str) -> str:
    """Without what a server still holds back, and what the model writes again with its next word."""
    return _AT_REST.match(raw)[0]


def _inside_a_value(raw: str) -> Optional[str]:
    """Arguments up to the last value something is written in: cut between two, the model writes the
    end of the first one again."""
    quotes = [quote.start(1) for quote in re.finditer(r'(?<!\\)(?:\\\\)*(")', raw)]
    for end in (len(raw), *reversed(quotes[-_QUOTES_BACK:])):
        body = _last_string(_at_rest(raw[:end]) + _CUT_HERE)
        if body.endswith(_CUT_HERE) and body != _CUT_HERE:
            return raw[:end]
    return None


def _up_to_its_break(raw: str) -> str:
    """Arguments that end in line breaks and spaces, up to the last break, the others at rest."""
    kept = _at_rest(raw)
    return raw[: max(len(kept), raw.rfind("\\n", len(kept)) + 2)]


def _from_line(text: str, limit: int) -> str:
    """The end of a text, from the start of a line, or of a word where one line is all there is."""
    if len(text) <= limit:
        return text
    tail = text[-limit:]
    line = tail.find("\n") + 1
    return (
        tail[line:] if 0 < line <= limit // 2 else tail[re.match(r"\S*\s?", tail).end() :] or tail
    )


def _outline(text: str, limit: int) -> str:
    """The lines that open a text's blocks, outermost first, as far as whole levels fit ``limit``. The
    first line can open what the last one has to close (``<<'EOF'``). Without the count of what
    follows, a model takes the blocks for empty and writes them again."""
    lines = text.split("\n")
    levels: dict[tuple[int, bool], list[int]] = {}
    below = first = 0
    for at in range(len(lines) - 1, -1, -1):
        line = lines[at].lstrip()
        if not line:
            continue
        indent = len(lines[at]) - len(line)
        # A closing bracket opens nothing.
        if len(line.rstrip()) > 2 and (not indent or below > indent):
            levels.setdefault((indent, below <= indent), []).append(at)
        below, first = indent, at
    taken = len(lines[first]) + len(_FOLDED) + 4
    shown = [first] if taken <= limit // 2 else []
    limit -= taken * len(shown)
    for _, level in sorted(levels.items()):
        level = [at for at in level if at not in shown]
        size = sum(len(lines[at]) + 1 + len(_FOLDED.format(999)) for at in level)
        if size <= limit:
            limit -= size
            shown += level
    shown.sort()
    folded = [after - at - 1 for at, after in zip(shown, [*shown[1:], len(lines)])]
    return "\n".join(
        lines[at] + (_FOLDED.format(count) if count > 1 else "") for at, count in zip(shown, folded)
    )


def _in_short(text: str, limit: int, outlined: bool) -> str:
    """The end of a text that goes on, and before it an outline of the rest: a model that sees only
    the end writes again what stood before."""
    if len(text) <= limit or not outlined:
        return _from_line(text, limit)
    end = _from_line(text, limit - limit // 4)
    outline = _outline(text[: -len(end)], limit // 4)
    if outline and "\n" not in outline:
        # Nothing but the first line: its room goes to the end.
        end = _from_line(text, limit - len(outline) - 1)
        outline = _outline(text[: -len(end)], limit // 4)
    return f"{outline}\n{end}" if outline else _from_line(text, limit)


def open_call(
    calls: list[dict],
    text: str,
    *,
    render: Callable[[Optional[dict]], Optional[str]],
    limit: int,
    outlined: bool,
) -> Optional[tuple[str, list[dict]]]:
    """A cut reply as the model itself wrote it, in ``limit`` characters, and its calls as far as they
    count; None where nothing is written in the last one yet. ``render`` gives the prompt that ends in
    a message, or that asks for one. Not ``outlined``, only the end of the last value is shown."""
    *whole, last = [{**call, "function": dict(call["function"])} for call in calls]
    raw = last["function"]["arguments"]
    # A value it is asked for may be empty; one that was cut there is begun again.
    written_in = raw if last.pop("asked", False) else _inside_a_value(raw)
    arguments = [_parsed(call["function"]["arguments"]) for call in whole]
    if None in arguments or written_in is None:
        return None

    def _as_written(raw: str, size: int, values: int) -> Optional[str]:
        """The value being written in ``size`` characters, the finished ones in ``values``, 0: whole."""
        parsed = [*arguments, _parsed(raw + _CUT_HERE)]
        *finished, end = _strings(parsed)
        if values:
            finished = [_in_short(value, values, outlined) for value in finished]
        end = _in_short(end[: -len(_CUT_HERE)], size, outlined) if size else ""
        written = [
            {
                **call,
                "function": {
                    **call["function"],
                    "arguments": json.dumps(entry, ensure_ascii = False),
                },
            }
            for call, entry in zip(
                [*whole, last], _with_strings(parsed, iter([*finished, end + _CUT_HERE]))
            )
        ]
        prompt = render({"role": "assistant", "content": _TEXT_HERE, "tool_calls": written}) or ""
        _, found, rest = prompt.rpartition(_TEXT_HERE)
        shown, ends, _ = rest.partition(_CUT_HERE)
        if not (found and ends):
            # Some templates put the text after the calls, or leave it out.
            start = render(None)
            shown, ends, _ = prompt.partition(_CUT_HERE)
            if not (start and ends and shown.startswith(start)):
                return None
            shown = shown[len(start) :]
        return text.rstrip() + shown if text.strip() else shown.lstrip()

    raw = _at_rest(written_in)
    for values in (0, *(limit // part for part in (4, 8, 16, 32))):
        opening = _as_written(raw, 0, values)
        if opening is None or 2 * len(opening) <= limit:
            break
    if opening is None or 2 * len(opening) > limit:
        return None
    size = limit - len(opening)
    shown = _as_written(raw, size, values)
    if shown and len(shown) > limit:
        # The format spells some characters with more than one.
        body = _last_string(raw + _CUT_HERE)[: -len(_CUT_HERE)]
        size = size * len(_in_short(body, size, outlined)) // (len(shown) - len(opening))
        shown = _as_written(raw, size, values)
    broken = _up_to_its_break(written_in)
    if shown and broken != raw:
        # Spelled out, a break shares a word with what is before it: without it the line goes on.
        after = _as_written(broken, size, values)
        if after and after.endswith("\\n"):
            raw, shown = broken, after
    last["function"]["arguments"] = raw
    return (shown, [*whole, last]) if shown else None


def before_the_outline(raw: str, shown: int) -> str:
    """Arguments up to where the model, going on after ``shown`` characters, copies the outline it saw:
    "[…12 lines…]" for lines, or functions without a body."""
    copied = [
        found.start() for sign in (_FOLD_WRITTEN, _HEAD_ALONE) if (found := sign.search(raw, shown))
    ]
    if not copied:
        return raw
    *_, line = _LINE_START.finditer(raw, 0, min(copied))
    return raw[: max(line.end(), shown)]


def without_the_copy(calls: list[dict], shown: int) -> Optional[tuple[int, str]]:
    """Ends the first call that copies the outline before the copy: its place and the new words it
    keeps, or None. ``shown``: how much of the first call was written before."""
    for at, call in enumerate(calls):
        raw = call["function"]["arguments"]
        own = before_the_outline(raw, 0 if at else shown)
        if own != raw:
            call["function"]["arguments"] = own
            return at, own[0 if at else shown :].replace("\\n", "").strip()
    return None


@contextmanager
def refusal_as_none(stream):
    """The opened ``stream``, or None where the server turns the request down."""
    with ExitStack() as stack:
        try:
            opened = stack.enter_context(stream)
        except RuntimeError as exc:
            if not re.match(r"llama-server returned (400|500)\b", str(exc)):
                raise
            opened = None, None
        yield opened


def is_whole(call: dict) -> bool:
    try:
        return isinstance(json.loads(call["function"]["arguments"], strict = False), dict)
    except ValueError:
        return False


def written(raw: str) -> str:
    """The value the model was writing if that makes up the call, else all arguments, so that what
    replaces a longer text is kept with it."""
    last = _last_string(raw)
    return last if 2 * len(last) >= len(raw) else raw


def _before_a_new_start(text: str) -> Optional[str]:
    """Up to where a text began once more: three blocks in a row that stood there before. Two files a
    command writes may open alike, so each has blocks of its own."""
    lines = text.splitlines(keepends = True)
    seen: set[str] = set()
    files: dict[str, set[str]] = {}
    again: list[str] = []
    opening = {""}
    at = began = 0
    for position, line in enumerate(lines):
        if _HEREDOC.match(line):
            seen, again = files.setdefault(line, set()), []
        inside = ""
        if len(line.strip()) >= 8 and not line[0].isspace() and not _FLOW.match(line):
            inside = next((after for after in lines[position + 1 :] if after.strip()), "")
        if inside[:1].isspace():
            block = line
            if not _DEFINES.match(line):
                body = takewhile(lambda after: after[0].isspace(), lines[position + 1 :])
                block = (line + "".join(body)).rstrip()
            if block not in seen:
                again = []
            elif block not in again:
                began = began if again else at
                again.append(block)
            if len(again) >= _LINES_AGAIN and began >= _CIRCLE_CHARS:
                # What a file opens with, as its imports, is written again with the rest.
                once = text[:began].rstrip().split("\n")
                while once[-1] in opening:
                    once.pop()
                return "\n".join(once).rstrip()
            seen.add(block)
        elif not seen:
            opening.add(line.rstrip("\n"))
        at += len(line)
    return None


def _after_one_round(text: str) -> Optional[str]:
    """A text that goes round in a circle for the third time, with the circle in it once. White space
    does not count: where a part goes on, it can differ."""
    places = [at for at, sign in enumerate(text) if not sign.isspace()]
    dense = "".join(text.split())
    end = dense[-_CIRCLE_CHARS // 4 :]
    before = dense.rfind(end, 0, -1)
    if before < 0:
        return None
    circle = len(dense) - len(end) - before
    at = len(dense)
    while at > circle and dense[at - 1] == dense[at - 1 - circle]:
        at -= 1
    again = len(dense) - at
    return text[: places[at]].rstrip() if again >= max(2 * circle, _CIRCLE_CHARS) else None


def before_it_repeated(raw: str) -> Optional[BeforeRepeat]:
    """Seeing a long call in short, a model can write all of it again, or one part without an end."""
    text = written(raw)
    if (once := _before_a_new_start(text)) is not None:
        then = "Run, move or edit that file instead of writing the text once more."
        return BeforeRepeat(once, _BEGAN_AGAIN, then)
    if (once := _after_one_round(text)) is not None:
        return BeforeRepeat(once, _WENT_ROUND, "Add only what is still missing to that file.")
    return None


def _lacks(value, schema) -> list[str]:
    """The required arguments that are not there yet, at any depth."""
    schema = schema if isinstance(schema, dict) else {}
    if isinstance(value, list):
        return [key for item in value for key in _lacks(item, schema.get("items"))]
    if not isinstance(value, dict):
        return []
    parts = schema.get("properties") or {}
    inside = [key for name, item in value.items() for key in _lacks(item, parts.get(name))]
    return inside + [key for key in schema.get("required") or () if key not in value]


def ended_where_it_began_again(call: dict, schema: dict) -> Optional[tuple[str, bool]]:
    """The arguments of a call whose text begins again from the top, with that text once, and whether
    they are whole: if not, they end open in the one short value that is missing. None where more is
    missing, or the text is no program as it stands."""
    value = _parsed(call["function"]["arguments"] + _CUT_HERE)
    *others, text = _strings(value) or [""]
    once = _before_a_new_start(text[: -len(_CUT_HERE)]) if text.endswith(_CUT_HERE) else None
    if once is None:
        return None
    if call["function"]["name"] == "python":
        try:
            ast.parse(once)
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            return None
    value, missing = _with_strings(value, iter([*others, once + "\n"])), _lacks(value, schema)
    if not missing:
        return json.dumps(value, ensure_ascii = False), True
    kind = (schema.get("properties") or {}).get(missing[0]) or {}
    if len(missing) > 1 or kind.get("type") != "string":
        return None
    return json.dumps({**value, missing[0]: ""}, ensure_ascii = False)[: -len('"}')], False


def _opening(raw: str) -> dict:
    """How the call began, as arguments a template can render."""
    from core.inference.tool_loop_controller import _unreadable_arguments_summary

    for size in range(_HEAD_CHARS, 0, -8):
        if (value := _parsed(raw[:size])) is not None:
            return value
    return _unreadable_arguments_summary(raw)


def _result(raw: str, save, room_chars: int) -> str:
    repeat = before_it_repeated(raw)
    text = repeat.text if repeat else written(raw)
    parts = [_NOT_RUN + (repeat.what if repeat else _CUT_OFF)]
    if len(text) > _WHOLE_CHARS:
        path, complete = save(text)
        lines = text.count("\n") + 1
        size = f"{len(text):,} characters" + (f", {lines:,} lines" if lines > 1 else "")
        saved = f" is saved to {path}. It" if path and complete else ""
        which = "up to there" if repeat else "written so far"
        tail = "\n".join(_from_line(text, _TAIL_CHARS).split("\n")[-_TAIL_LINES:])
        parts.append(f"The text {which} ({size}){saved} ends with:\n{tail}")
        if repeat and saved:
            parts.append(repeat.then)
    else:
        parts.append(f"The text written so far:\n{text}")
    if room_chars > 0:
        parts.append(
            f"The conversation is compacted now: one reply has room for about {room_chars:,} "
            "characters, reasoning included."
        )
    return "\n\n".join(parts)


def cut_turn(calls: list[dict], *, save, room_chars: int) -> CutTurn:
    """The calls of a cut reply, of which none ran, and results that say so."""
    from core.inference.tool_loop_controller import redact_studio_credentials

    kept, results = [], []
    for call in calls:
        name, raw = call["function"]["name"], call["function"]["arguments"]
        last = call is calls[-1]
        shown = None if last else _parsed(raw)
        shown = json.dumps(_opening(raw) if shown is None else shown, ensure_ascii = False)
        said = _result(raw, save, room_chars) if last else _NOT_RUN + _SIBLING
        function = {"name": name, "arguments": redact_studio_credentials(shown)}
        kept.append({"type": "function", "function": function, "id": call["id"]})
        content = redact_studio_credentials(said)
        results.append(
            {"role": "tool", "name": name, "content": content, "tool_call_id": call["id"]}
        )
    return CutTurn(kept, results)
