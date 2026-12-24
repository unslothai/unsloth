# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MLX and transformers: a reply that filled the window goes on where it stopped.

A call or an answer goes on in one more request whose prompt ends in that text, a thought from the
model's own notes of it. The tool loop reads all parts as the one reply they are.
"""

from __future__ import annotations

import json
import re
from typing import Callable, Container, Iterable, Iterator, Optional

from core.inference.context_refusal import ContextBudgetExceeded
from core.inference.context_window import _reply_floor
from core.inference.cut_calls import (
    _CUT_HERE,
    CutTurn,
    _in_short,
    _parsed,
    _strings,
    _without_dangling_escape,
    before_it_repeated,
    before_the_outline,
    cut_turn,
    ended_where_it_began_again,
)
from core.inference.cut_thought import CutThought, ReplyRoom, half_the_room, thought_tail
from core.inference.repetition_guard import is_repetition_dominated
from core.inference.tool_call_parser import TOOL_XML_SIGNALS, continue_after_length_message

_OPEN, _CLOSE = "<think>", "</think>"
_THOUGHTS = re.compile(r"(?:\s*<think>.*?</think>)+", re.S)
_QUOTE = '<|"|>'
_IN_A_TAG = re.compile(r"<[a-z][\w:]*(?:[= ][^<>\n]*)?\Z")
_VALUE = re.compile(r'"\w+"\s*:\s*\[?\s*"')
_OPENS_IN = 400
_JSON = re.compile(r"\[\s*\{|\{|(?<=\w)\(")
_SIGNS = re.compile(r"\\.|[\"'()\[\]{}]", re.DOTALL)
_ENDS = {"(": ")", "[": "]", "{": "}"}
# How a format can spell a text: as it is, or as in a JSON string, which some leave their quotes bare in.
_SPELLED = (
    lambda text: text,
    lambda text: json.dumps(text, ensure_ascii = False)[1:-1],
    lambda text: json.dumps(text)[1:-1],
    lambda text: json.dumps(text, ensure_ascii = False)[1:-1].replace('\\"', '"'),
)
# More cuts only while the parts are together no longer than this, as on llama-server.
_CUTS = 2
_TOKENS = 32_768
_STOPPED = 6


def _last_call(said: str) -> Optional[int]:
    found = max(map(said.rfind, TOOL_XML_SIGNALS))
    return found if found >= 0 else 0 if said[:1] == "{" else None


def _closed(said: str) -> str:
    """``said`` with its last call ended: the parser reads an open value in one format only."""
    from core.inference.tool_loop_controller import _repair_json_value

    begins = _last_call(said)
    if begins is None:
        return said
    *structure, _ = parts = said[begins:].split(_QUOTE)
    if structure:
        ends = []
        for sign in "".join(parts[::2]):
            if sign in "{[":
                ends.append("}" if sign == "{" else "]")
            elif sign in "}]" and ends:
                ends.pop()
        return said + _QUOTE * (len(structure) % 2) + "".join(reversed(ends))
    opened = _JSON.search(said, begins)
    if opened is None:
        return said
    if opened[0] == "(":
        said, quote, ends = _without_dangling_escape(said), "", []
        for sign in _SIGNS.findall(said, begins):
            if quote:
                quote = "" if sign == quote else quote
            elif sign in "\"'":
                quote = sign
            elif sign in _ENDS:
                ends.append(_ENDS[sign])
            elif ends:
                ends.pop()
        return said + quote + "".join(reversed(ends))
    value = _repair_json_value(_without_dangling_escape(said[opened.start() :]))
    return said[: opened.start()] + json.dumps(value, ensure_ascii = False) if value else said


def _half_written(said: str, calls_in: Callable[[str], list[dict]]) -> bool:
    """The parser reads a call with an open value in a tagged format, and leaves it out in others."""
    calls = calls_in(said)
    if calls:
        open_ended = calls_in(said + _CUT_HERE)[-1:]
        if _IN_A_TAG.search(said) or _CUT_HERE in json.dumps(open_ended):
            return True
    return len(calls_in(_closed(said))) > len(calls)


def _own_words(text: str, shown: int) -> str:
    """A reply taken up again after ``shown`` characters, up to where it copies the outline it saw."""
    raw = json.dumps(text, ensure_ascii = False)
    own = before_the_outline(raw, len(json.dumps(text[:shown], ensure_ascii = False)) - 1)
    return text if own == raw else json.loads(own + '"')


def _texts_in(said: str, begins: int, call: dict) -> Optional[list[tuple[int, str, Callable]]]:
    """Where each text of the ``call``'s arguments stands in ``said``, and how the format spells it:
    read from the call, so that no format has to be known. None where one is not found."""
    found, at = [], begins
    for text in filter(str.strip, _strings(_parsed(call["function"]["arguments"]))):
        places = ((said.find(spell(text), at), text, spell) for spell in _SPELLED)
        place = next((place for place in places if place[0] >= 0), None)
        if place is None:
            return None
        start, _, spell = place
        at = start + len(spell(text))
        if text[0] in "[{" and spell is _SPELLED[0]:
            # A list with bare quotes in it is read as text: what it opens with stays.
            inside = max((sign.end() for sign in _VALUE.finditer(text, 0, _OPENS_IN)), default = 0)
            start, text = start + inside, text[inside:]
        found.append((start, text, spell))
    return found


def _written_once(said: str, call: dict, schema: dict) -> Optional[tuple[str, dict, bool]]:
    """``said`` up to where the text of its last ``call`` begins again from the top, with the call
    ended there or open in the value it lacks; its arguments, and whether it is whole."""
    function = call["function"]
    # The parser closed the value that was being written.
    arguments = function["arguments"].rstrip("]} ").removesuffix('"')
    once = ended_where_it_began_again({"function": {**function, "arguments": arguments}}, schema)
    if once is None:
        return None
    arguments, whole = once
    parsed = _parsed(arguments)
    text = _strings(parsed)[-1 if whole else -2]
    begins = _last_call(said) or 0
    for spelled in (spell(text) for spell in _SPELLED):
        at = said.find(spelled, begins)
        if at >= 0:
            break
    else:
        return None
    # What follows the text in JSON, `"}], "path": "` or `"}]}`, spelled as this format has it.
    rest = arguments.rpartition(json.dumps(text, ensure_ascii = False)[:-1])[2]
    lists, _, key = rest[1:].partition(', "')
    key, opening = key.partition('"')[0], said[begins:at]
    if _QUOTE in opening:
        rest = _QUOTE + lists + (f",{key}:{_QUOTE}" if key else "")
    elif "<parameter=" in opening:
        rest = "" if spelled == text else '"' + (lists[:-1] if whole else lists)
        rest += "\n</parameter>\n" + (f"<parameter={key}>" if key else "</function>")
    return said[:at] + spelled + rest, parsed, whole


class CutReplies:
    def __init__(
        self,
        window: Optional[int],
        max_tokens: Optional[int] = None,
        prefilled: bool = False,
    ):
        self.room = ReplyRoom(window)
        self._window = self.room.window
        # As much as the window is the UI's "no cap".
        self._max_tokens = None if max_tokens == window else max_tokens
        self._prefilled = prefilled
        self.was_cut = False
        # How many replies in a row were cut inside a call that does not go on.
        self.stopped = 0
        # A reply that does not go on, with its cut call ended as the parser reads it.
        self.closed: Optional[str] = None
        self._per_token = 0.0
        self._refused = False
        self._schemas: dict = {}
        self._begin()

    def _begin(self) -> None:
        self.text = ""
        self.message: Optional[dict] = None
        self.thought: Optional[CutThought] = None
        self._notes: list[dict] = []
        # How much of the text the newest notes stand for.
        self._noted = self._cuts = self._tokens = 0
        # Not where the model has just copied the outline it saw.
        self._outlined = True

    @property
    def takes_up_thoughts(self) -> bool:
        """Whether a thought the window cuts now goes on, so nothing has to close it before."""
        return bool(self._window) and self._more(self._cuts + 1)

    @property
    def left(self) -> Optional[int]:
        """What is left of the caller's output cap, which the parts of a reply share."""
        return None if self._max_tokens is None else self._max_tokens - self._tokens

    def cap(self, asked: Optional[int]) -> Optional[int]:
        if not self.text:
            return asked
        return None if self.left is None else max(1, self.left)

    def _more(self, cuts: int) -> bool:
        # A few words each time end the run too.
        return cuts <= _CUTS or max(self._tokens, cuts * _reply_floor(self._window)) < _TOKENS

    def steps(self, count: int) -> Iterator[int]:
        """The rest of a cut reply is no step of its own."""
        step = -1
        while step + 1 < count:
            step += not (self.text or self.stopped)
            yield step

    def joined(self, stream: Iterable) -> Iterator:
        try:
            for part in stream:
                yield self._after_the_rest(part) if self.text and isinstance(part, str) else part
        except ContextBudgetExceeded:
            if not self.text:
                raise
            # What is there already is the reply, not an error.
            self._refused = True
            yield self.text

    def _after_the_rest(self, part: str) -> str:
        if self.message is not None:
            return self.text + part
        # A new reply that goes on with the thought.
        part = part.lstrip()
        if part != _OPEN and _OPEN.startswith(part):
            return self.text
        closed = self.text.endswith(_CLOSE)
        if part.startswith(_OPEN):
            part = part[len(_OPEN) :].lstrip()
        elif not self._prefilled:
            return self.text + ("" if closed else f"\n{_CLOSE}") + f"\n\n{part}"
        return self.text + (_OPEN if closed else "") + f"\n\n{part}"

    def _ended(
        self,
        tokens: int,
        cut: bool = False,
    ) -> bool:
        self.room.replied(tokens, cut = cut)
        # The part of the reply the notes stood for.
        self._told = self.text[: self._noted].replace(_OPEN, "").replace(_CLOSE, "").strip()
        self._begin()
        return False

    def goes_on(
        self,
        text: str,
        stats: dict,
        *,
        calls_in: Callable[[str], list[dict]],
        schemas: dict,
        ends: Container[str] = (),
    ) -> bool:
        """Whether the next request takes up the reply ``text``, with ``thought`` set only after its
        notes. A call of a tool in ``ends`` may run ended where its text begins again. ``stats`` say
        afterwards whether the reply counts as cut."""
        if self._refused:
            stats["finish_reason"], self._refused, self._per_token = "length", False, 0.0
            return self._ended(0)
        self.was_cut, self.closed, self._schemas = bool(self.text), None, schemas
        usage = stats.get("usage") or {}
        spent = int(usage.get("completion_tokens") or 0)
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        written = text[len(self.text) :]
        cut = stats.get("truncated") or stats.get("finish_reason") == "length"
        # The model writes the white space at the end again.
        text, copied_alone, unfinished = text.rstrip(), False, False
        if self.message and _last_call(self.message["content"]) is not None:
            own = _own_words(text, len(self.text))
            if own != text:
                # It goes on from before the copy, once without an outline to copy.
                cut, stats["finish_reason"], self.closed = True, "length", own
                copied_alone = not (self._outlined or own[len(self.text) :].strip())
                self._outlined, text = copied_alone, own.rstrip()
            else:
                self._outlined = True
                if not cut and _half_written(self._parts(text)[1], calls_in):
                    cut = unfinished = True
                    stats["finish_reason"] = "length"
        if not self._window or not cut or not (spent or unfinished):
            self.stopped = 0
            return self._ended(spent)
        self._cuts += 1
        self._tokens += spent
        thought, said = self._parts(text)
        ahead = text[: len(text) - len(said)]

        def read(said: str) -> tuple[list[dict], str]:
            for closed in (said, _closed(said)):
                calls = calls_in(closed) if said else []
                if calls:
                    return self._typed(calls), closed
            return [], said

        calls, closed = read(said)
        if closed != said:
            self.closed = ahead + closed
        has_room = self.left is None or self.left > 0
        name = calls[-1]["function"]["name"] if calls else None
        once = None
        if has_room and name in ends and name in schemas:
            once = _written_once(said, calls[-1], schemas[name])
        if once:
            begun, arguments, whole = once
            again, closed = read(begun)
            # A format it is not spelled right for goes on as it is.
            if again and _parsed(again[-1]["function"]["arguments"]) == arguments:
                calls, said, text, self.closed = again, begun, ahead + begun, ahead + closed
                if whole:
                    stats.update(truncated = False, finish_reason = "tool_calls")
                    self.was_cut, self.stopped = True, 0
                    return self._ended(spent)
        if not has_room:
            self._per_token = 0.0
        elif written.strip() or not unfinished:
            self._per_token = len(written) / max(1, spent)
        message = None
        if (
            has_room
            and not copied_alone
            and not unfinished
            and self._more(self._cuts)
            and written.strip()
            and not is_repetition_dominated(text[-len(written) :])
            and not (calls and before_it_repeated(calls[-1]["function"]["arguments"]))
        ):
            if said:
                limit = half_the_room(
                    len(self.message["content"]) if self.message else 0,
                    written = len(written),
                    spent = spent,
                    prompt_tokens = prompt_tokens,
                    window = self._window,
                )
                message = self._ending(said, limit, calls)
        else:
            thought = ""
        if message is None and not thought:
            return self._ended(spent, cut = True)
        self.room.replied(spent, cut = True)
        self.text, self.message = text, message
        if message is None:
            self.thought = CutThought(
                thought, min(len(written), len(thought)), spent, prompt_tokens, self._window
            )
        return True

    def _parts(self, text: str) -> tuple[str, str]:
        """The thought a reply is still in, and what it says after its thoughts: one is empty."""
        own = text[self._noted :]
        goes_on = self._noted and not text[: self._noted].endswith(_CLOSE)
        if goes_on or self._prefilled and not own.lstrip().startswith(_OPEN):
            own = _OPEN + own
        thoughts = _THOUGHTS.match(own)
        rest = own[thoughts.end() if thoughts else 0 :].strip()
        if rest.startswith(_OPEN):
            return rest[len(_OPEN) :].strip(), ""
        if not rest and thoughts:
            # A native reasoning channel is closed where the window cuts it.
            return own.removesuffix(_CLOSE).rpartition(_OPEN)[2].strip(), ""
        return "", rest

    def _typed(self, calls: list[dict]) -> list[dict]:
        """A tagged call has a list as text."""
        from core.inference.tool_loop_controller import coerce_arguments_by_schema

        typed = []
        for call in calls:
            function = call["function"]
            given = _parsed(function["arguments"])
            declared = (self._schemas.get(function["name"]) or {}).get("properties")
            value = coerce_arguments_by_schema(given, declared, repair = True) if given else given
            if value != given:
                call = {**call, "function": {**function, "arguments": json.dumps(value)}}
            typed.append(call)
        return typed

    def stands_for(self, calls: list[dict], *, save: Callable) -> Optional[CutTurn]:
        """What later prompts hold for the ``calls`` of a cut reply that does not go on; None where
        the turn ends there. ``save`` keeps what the last one wrote."""
        if not self._per_token or self.stopped >= _STOPPED:
            return None
        self.stopped += 1
        self.was_cut = True
        room = int(float(f"{self.room.tokens * self._per_token:.2g}"))
        return cut_turn(self._typed(calls), save = save, room_chars = room)

    def noted(self, conversation: list[dict], notes: str, spent: int) -> list[dict]:
        """``conversation`` with the ``notes`` of the cut thought in place of the ones before."""
        if self._notes and conversation[-2:] == self._notes:
            conversation = conversation[:-2]
        self._notes = [
            {"role": "assistant", "content": self.thought.carried_on(notes)},
            {"role": "user", "content": continue_after_length_message()},
        ]
        self._tokens += spent
        self._noted = len(self.text)
        self.thought = None
        return [*conversation, *self._notes]

    def shortened(self, message: dict) -> dict:
        """``message`` for later prompts, which a cut thought would fill: what the notes stand for
        goes, and of a long rest only the end stays."""
        if not self.was_cut:
            return message

        def rest(thought: str) -> str:
            return thought_tail(thought.strip().removeprefix(self._told), self._window // 4)

        if message.get("reasoning_content"):
            return {**message, "reasoning_content": rest(message["reasoning_content"])}
        thought, close, said = message["content"].rpartition(_CLOSE)
        if not close:
            return message
        opener = _OPEN if thought.lstrip().startswith(_OPEN) else ""
        thought = rest(thought.replace(_OPEN, "").replace(_CLOSE, ""))
        return {**message, "content": opener + thought + close + said}

    def _ending(self, said: str, limit: int, calls: list[dict]) -> Optional[dict]:
        """The message the next prompt ends in: the last part of ``said`` that fits ``limit``
        characters, and of a tool call also how it begins; None where the model cannot go on."""
        if len(said) > limit:
            begins = _last_call(said)
            if begins is None:
                said = _in_short(said, limit, self._outlined)
            else:
                said = self._call_in_short(said, limit, begins, calls)
        return {"role": "assistant", "content": said} if said else None

    def _call_in_short(
        self, said: str, limit: int, begins: int, calls: list[dict]
    ) -> Optional[str]:
        """A cut reply with the texts of its last call in short, and all that stands around them."""
        texts = _texts_in(said, begins, calls[-1]) if calls else None
        if not texts:
            return None
        *others, (start, text, spell) = texts
        ends = said[start + len(spell(text)) :]

        def in_short(text: str, size: int, spell: Callable) -> str:
            # Only a format that keeps line breaks shows an outline, see ``_own_words``.
            short = _in_short(text, size, self._outlined and spell is _SPELLED[0])
            over = len(spell(short)) - max(size, len(short))
            return spell(_in_short(short, max(1, size - over), False) if over > 0 else short)

        for part in (0, 4, 8, 16, 32):
            opening, at = "", 0
            for place, other, spelled in others:
                whole = spelled(other)
                opening += said[at:place]
                opening += in_short(other, limit // part, spelled) if part else whole
                at = place + len(whole)
            opening += said[at:start]
            for ahead in (0, begins):
                room = limit - len(opening) + ahead - len(ends)
                if 2 * room >= limit:
                    return opening[ahead:] + in_short(text, room, spell) + ends
        return None
