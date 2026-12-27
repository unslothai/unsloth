# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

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
from core.inference.repetition_guard import ends_in_cycle, is_repetition_dominated
from core.inference.tool_call_parser import TOOL_XML_SIGNALS, continue_after_length_message

_OPEN, _CLOSE = "<think>", "</think>"
_THOUGHTS = re.compile(r"(?:\s*<think>.*?</think>)+", re.S)
_QUOTE = '<|"|>'
# Also behind the name of an argument that has no value yet.
_IN_A_TAG = re.compile(r"(?:<[a-z][\w:]*(?:[= ][^<>\n]*)?|<arg_key>[^<]*(?:</[^<]*)?<?)\Z")
_VALUE = re.compile(r'"\w+"\s*:\s*\[?\s*"')
_JSON = re.compile(r"\[\s*\{|\{|(?<=\w)\(")
_SIGNS = re.compile(r"\\.|[\"'()\[\]{}]", re.DOTALL)
_ENDS = {"(": ")", "[": "]", "{": "}"}
# Ways a format can spell text: raw, or as in a JSON string, some with bare quotes.
_SPELLED = (
    lambda text: text,
    lambda text: json.dumps(text, ensure_ascii = False)[1:-1],
    lambda text: json.dumps(text)[1:-1],
    lambda text: json.dumps(text, ensure_ascii = False)[1:-1].replace('\\"', '"'),
)
# Beyond _CUTS, cuts go on only while the parts total under _TOKENS.
_CUTS = 2
_TOKENS = 32_768
_STOPPED = 6
# So many calls are no example of one in an answer.
_LIST = 3


def _last_call(said: str) -> Optional[int]:
    found = max(map(said.rfind, TOOL_XML_SIGNALS))
    return found if found >= 0 else 0 if said[:1] == "{" else None


def _closed(said: str) -> str:
    """Closes the last call, because the parser reads an open value in one format only."""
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
    """The parser reads a call with an open value in tagged formats and drops it in others."""
    calls = calls_in(said)
    if calls:
        open_ended = calls_in(said + _CUT_HERE)[-1:]
        if _IN_A_TAG.search(said) or _CUT_HERE in json.dumps(open_ended):
            return True
    return len(calls_in(_closed(said))) > len(calls)


def _own_words(text: str, shown: int) -> str:
    raw = json.dumps(text, ensure_ascii = False)
    own = before_the_outline(raw, len(json.dumps(text[:shown], ensure_ascii = False)) - 1)
    return text if own == raw else json.loads(own + '"')


def _texts_begin(said: str, begins: int, calls: list[dict]) -> list[int]:
    """Read from the parsed call, to be format-independent; bare-quote JSON is no call until whole."""
    found = [value.end() for value in _VALUE.finditer(said, begins)]
    for text in _strings(_parsed(calls[-1]["function"]["arguments"])) if calls else ():
        if text.strip():
            places = (said.find(spell(text), begins) for spell in _SPELLED)
            found += (place for place in places if place >= 0)
    return found


def _written_once(said: str, call: dict, schema: dict) -> Optional[tuple[str, dict, bool]]:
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
    # Re-spell what follows the text in JSON in this call's format.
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
        self.stopped = 0
        self.closed: Optional[str] = None
        # The last call of the reply is half written and must not run.
        self.drops_last = False
        # The calls of a reply that is only calls Studio does not run.
        self.unrun: list[str] = []
        self._per_token = 0.0
        self._refused = False
        self._schemas: dict = {}
        self._begin()

    def _begin(self) -> None:
        self.text = ""
        self.message: Optional[dict] = None
        self.thought: Optional[CutThought] = None
        self._notes: list[dict] = []
        self._noted = self._cuts = self._tokens = 0
        # Not where the model has just copied the outline it saw.
        self._outlined = True

    @property
    def takes_up_thoughts(self) -> bool:
        return bool(self._window) and self._more(self._cuts + 1)

    @property
    def left(self) -> Optional[int]:
        """The parts of a reply share the caller's output cap."""
        return None if self._max_tokens is None else self._max_tokens - self._tokens

    def cap(self, asked: Optional[int]) -> Optional[int]:
        if not self.text:
            # Without a cap the engine sizes the reply to the window.
            return asked if not self._window or self._max_tokens is not None else None
        return None if self.left is None else max(1, self.left)

    def _more(self, cuts: int) -> bool:
        # A few words each time end the run too.
        return cuts <= _CUTS or max(self._tokens, cuts * _reply_floor(self._window)) < _TOKENS

    def steps(self, count: int) -> Iterator[int]:
        """The rest of a cut reply is no step of its own."""
        step = 0
        while step < count:
            yield step
            step += not (self.text or self.stopped)

    def joined(self, stream: Iterable) -> Iterator:
        try:
            for part in stream:
                yield self._after_the_rest(part) if self.text and isinstance(part, str) else part
        except ContextBudgetExceeded:
            if not self.text:
                raise
            self._refused = True
            yield self.text

    def _after_the_rest(self, part: str) -> str:
        if self.message is not None:
            return self.text + part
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
        self._told = self.text[: self._noted].replace(_OPEN, "").replace(_CLOSE, "").strip()
        self._begin()
        return False

    def goes_on(
        self,
        text: str,
        stats: dict,
        *,
        calls_in: Callable[..., list[dict]],
        schemas: dict,
        ends: Container[str] = (),
        runs: Optional[int] = None,
        bare: Optional[Callable[[str], Optional[list[str]]]] = None,
    ) -> bool:
        """True if the next request resumes text (with thought: only after notes); tools in ends may run ended at a restart;
        runs is how many calls of one reply run; with it, calls_in takes whole = True to leave out a half-written call;
        bare, only where Studio runs the calls, gives the whole calls of a text that is only calls without a marker."""
        self.drops_last, self.unrun = False, []
        if self._refused:
            stats["finish_reason"], self._refused, self._per_token = "length", False, 0.0
            return self._ended(0)
        self.was_cut, self.closed, self._schemas = bool(self.text), None, schemas
        usage = stats.get("usage") or {}
        spent = int(usage.get("completion_tokens") or 0)
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        written = text[len(self.text) :]
        cut = stats.get("truncated") or stats.get("finish_reason") == "length"
        # The model writes the trailing white space again.
        text, copied_alone, unfinished = text.rstrip(), False, False
        if self.message and _last_call(self.message["content"]) is not None:
            own = _own_words(text, len(self.text))
            if own != text:
                # Resume before the copy, once without an outline to copy.
                cut, stats["finish_reason"], self.closed = True, "length", own
                copied_alone = not (self._outlined or own[len(self.text) :].strip())
                self._outlined, text = copied_alone, own.rstrip()
            else:
                self._outlined = True
                if not cut and _half_written(self._parts(text)[1], calls_in):
                    cut = unfinished = True
                    stats["finish_reason"] = "length"
        if bare and runs and not cut:
            said = self._parts(text)[1]
            if len(listed := bare(said) or ()) >= _LIST and not calls_in(said):
                self.unrun = listed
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
        # A list whose rest cannot run (the whole calls are all a reply may run) or only repeats calls ends here.
        written_calls = bare(said) if bare and runs else None
        if (has_room or bare) and runs and max(len(calls), len(written_calls or ())) >= runs:
            # Some formats read only the first call unless the last may be open.
            whole = max(calls[:-1], self._typed(calls_in(said, whole = True)), key = len)
            half = len(said) // 2
            listed, earlier = [json.dumps(call["function"]) for call in whole], None
            if len(written_calls or ()) > len(listed):
                listed, earlier = written_calls, bare(said[:half])
            different = len(set(listed))
            again = (
                len(listed) - different >= runs
                and ends_in_cycle(said, half)
                # The calls repeat, not the text of one long call.
                and len(listed) - len(calls_in(said[:half]) if earlier is None else earlier) > 1
            )
            if different >= runs or again:
                stats.update(truncated = False, finish_reason = "tool_calls")
                self.was_cut, self.stopped = True, 0
                self.drops_last = 0 < len(whole) < len(calls)
                self.unrun = [] if whole else written_calls or []
                return self._ended(spent)
        if not calls and len(written_calls or ()) >= _LIST:
            stats.update(truncated = False, finish_reason = "tool_calls")
            self.unrun = written_calls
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
        """Returns (open thought, text after thoughts); one of them is empty."""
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
        """None means the turn ends; save keeps what the last call wrote."""
        if not self._per_token or self.stopped >= _STOPPED:
            return None
        self.stopped += 1
        self.was_cut = True
        room = int(float(f"{self.room.tokens * self._per_token:.2g}"))
        return cut_turn(self._typed(calls), save = save, room_chars = room)

    def noted(self, conversation: list[dict], notes: str, spent: int) -> list[dict]:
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
        if len(said) > limit:
            begins = _last_call(said)
            ahead = start = 0
            if begins is not None:
                # The call has to be whole up to a text. A later one may begin too far down.
                texts = _texts_begin(said, begins, calls)
                start = max((at for at in texts if 2 * (at - begins) <= limit), default = None)
                if start is None:
                    return None
                ahead = 0 if 2 * start <= limit else begins
            said = said[ahead:start] + _in_short(
                said[start:], limit - (start - ahead), self._outlined
            )
        return {"role": "assistant", "content": said}
