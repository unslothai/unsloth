# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A tool call the window cut off: it never runs half-written, and nothing written in it is lost.

The model goes on writing it where it stopped, from the end of what it wrote (``open_call``). A
program or file it begins to write a second time ends where it did (``ended_where_it_began_again``),
and lines that only copy the outline it saw are left out (``before_the_outline``). Where going on
cannot be, the turn stays an ordinary tool exchange: the call keeps how it began, and its
result says that it did not run, where the whole text is saved, how that text ends, and how much a
reply can hold now (``cut_turn``).
"""

from __future__ import annotations

import ast
import json
import re
from collections import deque
from contextlib import ExitStack, contextmanager
from typing import Callable, NamedTuple, Optional

_HEAD_CHARS = 240
_TAIL_CHARS = 480
_TAIL_LINES = 8
_LINES_AGAIN = 3
# How much text has to stand there again, to be a circle and no table or list.
_CIRCLE_CHARS = 2_400
# Cut between two values, a call is taken back over at most this many quotes: `", "key": "`.
_QUOTES_BACK = 6
# A save is worth a file only when the two ends shown do not already cover it.
_WHOLE_CHARS = 640
_NOT_RUN = (
    "This call did not run: the context window was full before it was completely written, so it "
    "was cut off."
)
_BEGAN_AGAIN = (
    "This call did not run: its text had begun again from the top when the context window was full."
)
_WENT_ROUND = (
    "This call did not run: it was writing the same part over and over when the context window was "
    "full."
)
_SIBLING = (
    "This call did not run: another call in the same reply was cut off when the context window "
    "was full."
)
_FOLDED = "  […{} lines…]"
_FOLD_WRITTEN = re.compile(r"\s\s\[(?:…|\\u2026)\d+ lines(?:…|\\u2026)\]")
# A function without a body before the next one, as an outline has them and no program does.
_HEAD_ALONE = re.compile(r'(?<=\\n)(?:def|class) (?:[^\\"]|\\[^n])*:\\n(?=(?:def|class) )')
# Where a line starts in the text of a JSON string: behind a break, or with the string.
_LINE_START = re.compile(r'(?<!\\)(?:\\\\)*(?:\\n|")')
_DANGLING_ESCAPE = re.compile(r"\\(?:u[0-9a-fA-F]{0,3})?\Z")
# White space, or the first half of a character pair, as the end of a JSON string has it.
_LOOSE_END = re.compile(r"(?:\s|\\(?:[nrt]|u[dD][89abAB][0-9a-fA-F]{2}))\Z")
_TEXT_HERE = "@@cut-reply-text@@"
_CUT_HERE = "@@cut-reply-ends@@"


class CutTurn(NamedTuple):
    calls: list[dict]
    results: list[dict]


class BeforeRepeat(NamedTuple):
    """What a call wrote before it wrote the same again, and what its result says about that."""

    text: str
    what: str
    then: str


class OpenReply(NamedTuple):
    """A cut reply the next request goes on with: the message it ends in, every call as far as it
    is written, what stood before them, and what the cards in the chat show of them."""

    message: dict
    calls: list[dict]
    text: str
    thought: str
    cards: dict[str, str]
    streamed: set[str]
    shown_ahead: str

    @property
    def size(self) -> int:
        """Characters of it that stand in the prompt."""
        return sum(len(self.message.get(key) or "") for key in ("content", "reasoning_content"))


def _without_dangling_escape(raw: str) -> str:
    end = _DANGLING_ESCAPE.search(raw)
    if end and (end.start() - len(raw[: end.start()].rstrip("\\"))) % 2 == 0:
        return raw[: end.start()]
    return raw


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


def _at_rest(raw: str) -> str:
    """Arguments up to the last thing written in them: what a server still holds back of a value,
    and what the model writes again with its next word, is left out."""
    raw = _without_dangling_escape(raw)
    while end := _LOOSE_END.search(raw):
        kept = raw[: end.start()]
        if end[0][0] == "\\" and (len(kept) - len(kept.rstrip("\\"))) % 2:
            break
        raw = kept
    return raw


def _inside_a_value(raw: str) -> Optional[str]:
    """Arguments up to the last value something is written in. Of a call cut between two values, that
    leaves the end of the last one for the model to write again."""
    ends = [len(raw)]
    for quote in re.finditer(r'(?<!\\)(?:\\\\)*(")', raw):
        ends.append(quote.start(1))
    for end in sorted(set(ends[:1] + ends[-_QUOTES_BACK:]), reverse = True):
        body = next(reversed(_strings(_parsed(_at_rest(raw[:end]) + _CUT_HERE))), "")
        if body.endswith(_CUT_HERE) and body != _CUT_HERE:
            return raw[:end]
    return None


def _up_to_its_break(raw: str) -> str:
    """Arguments that end in line breaks and spaces, up to the last break, the others at rest."""
    kept = _at_rest(raw)
    return raw[: max(len(kept), raw.rfind("\\n", len(kept)) + 2)]


def _in_brief(value, limit: int, outlined: bool):
    """The same value with every long text in it in short."""
    if isinstance(value, str):
        return _in_short(value, limit, outlined)
    if isinstance(value, dict):
        return {key: _in_brief(item, limit, outlined) for key, item in value.items()}
    if isinstance(value, list):
        return [_in_brief(item, limit, outlined) for item in value]
    return value


def _with_last_string(value, text: str):
    if isinstance(value, str):
        return text
    key = list(value)[-1] if isinstance(value, dict) else -1
    changed = dict(value) if isinstance(value, dict) else list(value)
    changed[key] = _with_last_string(changed[key], text)
    return changed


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
    """Of a text laid out by indentation, as code is, the lines that open its blocks and those at its
    left edge, outermost first: each level that fits ``limit`` characters as a whole. A line that
    others follow says how many, as an editor does with a folded block: a model that sees the bare
    lines takes the blocks for empty and writes them again."""
    lines = text.split("\n")
    indents = [len(line) - len(line.lstrip()) if line.strip() else None for line in lines]
    levels: dict[tuple[int, bool], list[int]] = {}
    below = 0
    for at in range(len(lines) - 1, -1, -1):
        if indents[at] is None:
            continue
        # A closing bracket opens nothing.
        if len(lines[at].strip()) > 2 and (not indents[at] or below > indents[at]):
            levels.setdefault((indents[at], below <= indents[at]), []).append(at)
        below = indents[at]
    shown: list[int] = []
    for _, level in sorted(levels.items()):
        size = sum(len(lines[at]) + 1 + len(_FOLDED.format(999)) for at in level)
        if size <= limit:
            limit -= size
            shown += level
    shown.sort()
    folded = [after - at - 1 for at, after in zip(shown, [*shown[1:], len(lines)])]
    return "\n".join(
        lines[at] + (_FOLDED.format(count) if count > 1 else "") for at, count in zip(shown, folded)
    )


def _in_short(
    text: str,
    limit: int,
    outlined: bool = True,
) -> str:
    """The end of a text that goes on, and before it an outline of the rest: a model that sees only
    the end writes again what stood before."""
    if len(text) <= limit:
        return text
    if not outlined:
        return _from_line(text, limit)
    end = _from_line(text, limit - limit // 4)
    outline = _outline(text[: -len(end)], limit // 4)
    return f"{outline}\n{end}" if outline else _from_line(text, limit)


def open_call(
    calls: list[dict],
    text: str,
    *,
    render: Callable[[Optional[dict]], Optional[str]],
    limit: int,
    outlined: bool = True,
) -> Optional[tuple[str, list[dict]]]:
    """A cut reply in the model's own words, for it to go on with, and its calls as far as they
    count; None where nothing is written in the last one yet. A call that is ``asked`` for the value
    it ends in goes on in that. ``render`` gives the prompt that ends
    in one assistant message, or that asks for one. Of the value being written an outline and the
    last part are kept, of finished ones as much as leaves it half the room, all in ``limit``
    characters. Not ``outlined``, where the model wrote the outline off, only the last part is."""
    *whole, last = [{**call, "function": dict(call["function"])} for call in calls]
    # A value it is asked for may be empty. One the window cut there is begun again.
    asked = last.pop("asked", False)
    written_in = (
        last["function"]["arguments"] if asked else _inside_a_value(last["function"]["arguments"])
    )
    arguments = [_parsed(call["function"]["arguments"]) for call in whole]
    if None in arguments or written_in is None:
        return None

    def _as_written(raw: str, size: int, values: int) -> Optional[str]:
        """The reply with the value being written in ``size`` characters, and the finished ones in
        ``values`` each, 0 for as they are."""
        parsed = [*arguments, _parsed(raw + _CUT_HERE)]
        end = next(reversed(_strings(parsed[-1])))[: -len(_CUT_HERE)]
        end = _in_short(end, size, outlined) if size else ""
        if values:
            parsed = _in_brief(parsed, values, outlined)
        parsed[-1] = _with_last_string(parsed[-1], end + _CUT_HERE)
        message = {
            "role": "assistant",
            "content": _TEXT_HERE,
            "tool_calls": [
                {
                    **call,
                    "function": {
                        **call["function"],
                        "arguments": json.dumps(entry, ensure_ascii = False),
                    },
                }
                for call, entry in zip([*whole, last], parsed)
            ],
        }
        prompt = render(message) or ""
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
        body = _strings(_parsed(raw + _CUT_HERE))[-1][: -len(_CUT_HERE)]
        size = size * len(_in_short(body, size, outlined)) // (len(shown) - len(opening))
        shown = _as_written(raw, size, values)
    broken = _up_to_its_break(written_in)
    if shown and broken != raw:
        # A break the format spells out shares a word with what stands before it, so a text that
        # ends before the break reads as if the line went on.
        after = _as_written(broken, size, values)
        if after and after.endswith("\\n"):
            raw, shown = broken, after
    last["function"]["arguments"] = raw
    return (shown, [*whole, last]) if shown else None


def before_the_outline(raw: str, shown: int) -> str:
    """Arguments up to where a call that was taken up again after ``shown`` characters goes on like
    the outline it saw of itself: with "[…12 lines…]" for lines, or with functions without a body."""
    copied = [
        found.start() for sign in (_FOLD_WRITTEN, _HEAD_ALONE) if (found := sign.search(raw, shown))
    ]
    if not copied:
        return raw
    *_, line = _LINE_START.finditer(raw, 0, min(copied))
    return raw[: max(line.end(), shown)]


class Refusal:
    """The answer of a server that does not go on with a call, as the stream of its rest."""

    def __init__(self, message: str):
        self._message = message

    def events(self):
        yield f"data: {json.dumps({'error': {'message': self._message}})}\n"


@contextmanager
def refusal_as_event(stream):
    """The opened ``stream``, or a ``Refusal`` where the server turned the request down."""
    with ExitStack() as stack:
        try:
            opened = stack.enter_context(stream)
        except RuntimeError as exc:
            if not re.match(r"llama-server returned (400|500)\b", str(exc)):
                raise
            opened = Refusal(str(exc)), None
        yield opened


def is_whole(call: dict) -> bool:
    """Whether the model wrote this call to its end, as nothing repaired."""
    try:
        return isinstance(json.loads(call["function"]["arguments"], strict = False), dict)
    except (TypeError, ValueError):
        return False


def written(raw: str) -> str:
    """What the model was writing: the one long value when a single one makes up the call, as a
    command, a script or a file's content does, else the arguments as they stand."""
    longest = max(_strings(_parsed(raw)), key = len, default = "")
    return longest if 2 * len(longest) >= len(raw) else raw


def _before_a_new_start(text: str) -> Optional[str]:
    """Up to where a text began once more: three of its opening lines in a row that stood there
    before tell."""
    lines = text.splitlines(keepends = True)
    seen: set[str] = set()
    again: list[str] = []
    opening: set[str] = {""}
    at = began = 0
    for position, line in enumerate(lines):
        inside = ""
        if len(line.strip()) >= 8 and not line[0].isspace():
            inside = next((after for after in lines[position + 1 :] if after.strip()), "")
        if inside[:1].isspace():
            if line not in seen:
                again = []
            elif line not in again:
                began = began if again else at
                again.append(line)
            if len(again) == _LINES_AGAIN:
                # What a file opens with, as its imports, is written again with the rest.
                once = text[:began].rstrip().split("\n")
                while once[-1] in opening:
                    once.pop()
                return "\n".join(once).rstrip()
            seen.add(line)
        elif not seen:
            opening.add(line.rstrip("\n"))
        at += len(line)
    return None


def _after_one_round(text: str) -> Optional[str]:
    """A text that ends in a circle, going round for the third time, with the circle in it once.
    White space does not count: where a part goes on, it can differ."""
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
    """What the model was writing up to where it wrote the same text once more, or None. Seeing a
    long call in short, a model can write all of it again, or one part of it, without an end."""
    text = written(raw)
    once = _before_a_new_start(text)
    if once is not None:
        return BeforeRepeat(
            once, _BEGAN_AGAIN, "Run, move or edit that file instead of writing the text once more."
        )
    once = _after_one_round(text)
    if once is not None:
        return BeforeRepeat(once, _WENT_ROUND, "Add only what is still missing to that file.")
    return None


def _lacks(value, schema) -> list[str]:
    """What a call may not go without and its arguments do not have yet, at any depth."""
    schema = schema if isinstance(schema, dict) else {}
    if isinstance(value, list):
        return [key for item in value for key in _lacks(item, schema.get("items"))]
    if not isinstance(value, dict):
        return []
    parts = schema.get("properties") or {}
    inside = [key for name, item in value.items() for key in _lacks(item, parts.get(name))]
    return inside + [key for key in schema.get("required") or () if key not in value]


def ended_where_it_began_again(call: dict, schema: dict) -> Optional[tuple[str, bool]]:
    """The arguments of a call whose text begins again from the top, as they stood when it had been
    written once: its text ended there, only the call did not. With whether that is the whole call;
    if not, they end in the one short value that is missing, for the model to write. None where
    more is missing, or the text is no program as it stands."""
    value = _parsed(call["function"]["arguments"] + _CUT_HERE)
    text = next(reversed(_strings(value)), "")
    once = _before_a_new_start(text[: -len(_CUT_HERE)]) if text.endswith(_CUT_HERE) else None
    if once is None:
        return None
    if call["function"]["name"] == "python":
        try:
            ast.parse(once)
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            return None
    value, missing = _with_last_string(value, once + "\n"), _lacks(value, schema)
    if not missing:
        return json.dumps(value, ensure_ascii = False), True
    kind = (schema.get("properties") or {}).get(missing[0]) or {}
    if len(missing) > 1 or kind.get("type") != "string":
        return None
    return json.dumps({**value, missing[0]: ""}, ensure_ascii = False)[: -len('"}')], False


def _opening(raw: str) -> str:
    """How the call began, as arguments that parse: a template cannot render any others."""
    from core.inference.tool_loop_controller import _unreadable_arguments_summary

    for size in range(_HEAD_CHARS, 0, -8):
        value = _parsed(raw[:size])
        if value is not None:
            return json.dumps(value, ensure_ascii = False)
    return json.dumps(_unreadable_arguments_summary(raw))


def _tail(text: str) -> str:
    lines = text[-_TAIL_CHARS:].split("\n")
    if len(text) > _TAIL_CHARS and len(lines) > 1:
        lines = lines[1:]
    return "\n".join(lines[-_TAIL_LINES:])


def thought_tail(thought: str, limit: int) -> str:
    """The end of a thought, from the start of a word."""
    thought = thought.strip()
    if len(thought) <= limit:
        return thought
    tail = thought[-limit:]
    return tail[re.match(r"\S*\s*", tail).end() :] or tail


def half_the_room(
    carried: int, *, written: int, spent: int, prompt_tokens: int, window: int
) -> int:
    """Characters that fill half the room a cut reply had, for what stays of it. ``written``
    characters took ``spent`` tokens, and ``carried`` more stood in the prompt already."""
    per_token = max(1, written) / max(1, spent)
    room = window - max(0, prompt_tokens - int(carried / per_token))
    return int(max(room, window // 4) // 2 * per_token)


def open_thought(thought: str, *, written: int, spent: int, prompt_tokens: int, window: int) -> str:
    """What stays of a thought the window cut, for the model to go on from: its end. The last
    ``written`` characters of it took ``spent`` tokens."""
    limit = half_the_room(
        len(thought) - written,
        written = written,
        spent = spent,
        prompt_tokens = prompt_tokens,
        window = window,
    )
    return thought_tail(thought, limit)


def _result(raw: str, save, room_chars: int) -> str:
    repeat = before_it_repeated(raw)
    text = repeat.text if repeat else written(raw)
    parts = [repeat.what if repeat else _NOT_RUN]
    if len(text) > _WHOLE_CHARS:
        path, complete = save(text)
        lines = text.count("\n") + 1
        size = f"{len(text):,} characters" + (f", {lines:,} lines" if lines > 1 else "")
        saved = f" is saved to {path}. It" if path and complete else ""
        which = "up to there" if repeat else "written so far"
        parts.append(f"The text {which} ({size}){saved} ends with:\n{_tail(text)}")
        if repeat and saved and complete:
            parts.append(repeat.then)
    else:
        parts.append(f"The text written so far:\n{text}")
    if room_chars > 0:
        parts.append(
            f"The conversation is compacted now: one reply has room for about {room_chars:,} "
            "characters, reasoning included."
        )
    return "\n\n".join(parts)


def cut_turn(
    calls: list[dict],
    *,
    save,
    room_chars: int = 0,
) -> CutTurn:
    """The calls of a cut reply and their results. Only the last one was still being written, but
    none of them ran."""
    from core.inference.tool_loop_controller import redact_studio_credentials

    kept, results = [], []
    for position, call in enumerate(calls, 1):
        function = call.get("function") or {}
        name = str(function.get("name") or "")
        raw = function.get("arguments")
        raw = raw if isinstance(raw, str) else json.dumps(raw or {}, ensure_ascii = False)
        last = position == len(calls)
        whole = None if last else _parsed(raw)
        shown = _opening(raw) if whole is None else json.dumps(whole, ensure_ascii = False)
        entry = {
            "type": "function",
            "function": {"name": name, "arguments": redact_studio_credentials(shown)},
        }
        result = {
            "role": "tool",
            "name": name,
            "content": redact_studio_credentials(
                _result(raw, save, room_chars) if last else _SIBLING
            ),
        }
        if call.get("id"):
            entry["id"] = result["tool_call_id"] = call["id"]
        kept.append(entry)
        results.append(result)
    return CutTurn(kept, results)


class ReplyRoom:
    """Tokens to keep free for the reply once the window has cut one off in this request.

    The usual share is a quarter of the window. After a cut it follows the size of the last two
    replies, up to half the window, and falls back when they get short again."""

    def __init__(self, window: int):
        self.window = window or 0
        self._sizes: deque = deque(maxlen = 2)
        self._cut = False

    def replied(
        self,
        tokens: int,
        cut: bool = False,
    ) -> None:
        self._cut = self._cut or cut
        self._sizes.append(max(0, tokens) * (2 if cut else 1.25))

    @property
    def tokens(self) -> int:
        usual = self.window // 4
        if not self._cut or not self._sizes:
            return usual
        return max(usual, min(self.window // 2, int(max(self._sizes))))

    def percent(self, asked: Optional[int]) -> Optional[int]:
        """The share of the window a prompt may fill, as the "Auto-compact at" setting has it."""
        if self.window <= 1 or self.tokens <= self.window // 4:
            return asked
        ours = 100 * (self.window - self.tokens) // self.window
        return min(asked, ours) if asked else ours
