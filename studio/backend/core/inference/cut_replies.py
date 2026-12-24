# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MLX and transformers: a reply that filled the window goes on where it stopped.

These models are read as plain text, so a call or an answer goes on in one more request whose prompt
ends in that text. A text it begins to write a second time ends where the first one did, and what it
copies of the outline it saw is left out. A thought goes on from the model's own notes of it, as on
llama-server. The tool loop reads all parts as the one reply they are.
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
from core.inference.tool_call_parser import continue_after_length_message

_OPEN, _CLOSE = "<think>", "</think>"
# What stands before a value of a call, in each of the formats.
_VALUE = re.compile(r'<parameter=[^>\n]*>\s*|"\w+"\s*:\s*\[?\s*"|<\|"\|>')
_QUOTE = '<|"|>'
_IN_A_TAG = re.compile(r"<p\w*(?:=[^<>]*)?\Z")
_JSON = re.compile(r"\[\s*\{|\{")
# Any reply may be cut twice. More often only while its parts are together no longer than this, as on
# llama-server: a model that never ends its reply has to stop somewhere.
_CUTS = 2
_TOKENS = 32_768
# A model whose calls are cut this often in a row does not get on.
_STOPPED = 6


def _in_parts(text: str) -> tuple[str, str]:
    """The thought a reply is still in, and what it says after its thoughts. One of them is empty."""
    at = 0
    while text[at:].lstrip().startswith(_OPEN):
        start = text.index(_OPEN, at) + len(_OPEN)
        end = text.find(_CLOSE, start)
        if end < 0:
            return text[start:], ""
        at = end + len(_CLOSE)
    return "", text[at:]


def _last_call(said: str, calls_begin: Iterable[str]) -> Optional[int]:
    """Where the last call in what a reply says begins."""
    found = [at for sign in calls_begin if (at := said.rfind(sign)) >= 0]
    return max(found) if found else 0 if said[:1] == "{" else None


def _closed(said: str, calls_begin: Iterable[str]) -> str:
    """What a cut reply says, with its last call ended where it was cut: the parser reads a value
    that is still open in one of the formats only."""
    from core.inference.tool_loop_controller import _repair_json_value

    begins = _last_call(said, calls_begin)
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
    value = _repair_json_value(_without_dangling_escape(said[opened.start() :]))
    return said[: opened.start()] + json.dumps(value, ensure_ascii = False) if value else said


def _half_written(
    said: str, calls_in: Callable[[str], list[dict]], calls_begin: Iterable[str]
) -> bool:
    """Whether what a reply says ends inside a call. The parser runs one whose value is still open
    in a tagged format, and leaves out one that is not closed in the others."""
    calls, open_ended = calls_in(said), calls_in(said + _CUT_HERE)
    if calls and (
        _IN_A_TAG.search(said)
        or open_ended
        and _CUT_HERE in open_ended[-1]["function"]["arguments"]
    ):
        return True
    closed = calls_in(_closed(said, calls_begin))
    return len(closed) > len(calls) and closed[: len(calls)] == calls


def _own_words(text: str, shown: int) -> str:
    """A reply that was taken up again after ``shown`` characters, up to where it goes on like the
    outline it saw. Only a format that keeps line breaks shows one: its text is read as a string."""
    raw = json.dumps(text, ensure_ascii = False)
    own = before_the_outline(raw, len(json.dumps(text[:shown], ensure_ascii = False)) - 1)
    return text if own == raw else json.loads(own + '"')


def _typed(calls: list[dict], schemas: dict) -> list[dict]:
    """The calls with their arguments as the tools declare them: a tagged call has a list as text."""
    from core.inference.tool_loop_controller import coerce_arguments_by_schema

    typed = []
    for call in calls:
        function = call["function"]
        given = _parsed(function["arguments"])
        declared = (schemas.get(function["name"]) or {}).get("properties")
        value = coerce_arguments_by_schema(given, declared, repair = True) if given else given
        if value != given:
            call = {**call, "function": {**function, "arguments": json.dumps(value)}}
        typed.append(call)
    return typed


def _written_once(
    said: str, call: dict, schema: dict, calls_begin: Iterable[str]
) -> Optional[tuple[str, str, bool]]:
    """What a reply says up to where the text of its last ``call`` begins again from the top, with
    the call ended there or open in the value it lacks; its arguments, and whether it is whole."""
    function = call["function"]
    # The parser closed the value that was being written.
    arguments = function["arguments"].rstrip("]} ").removesuffix('"')
    once = ended_where_it_began_again({"function": {**function, "arguments": arguments}}, schema)
    if once is None:
        return None
    arguments, whole = once
    text = _strings(_parsed(arguments))[-1 if whole else -2]
    begins = _last_call(said, calls_begin) or 0
    for spelled in (text, *(json.dumps(text, ensure_ascii = way)[1:-1] for way in (False, True))):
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
    return said[:at] + spelled + rest, arguments, whole


def _begins_again(calls: list[dict]) -> bool:
    return bool(calls) and before_it_repeated(calls[-1]["function"]["arguments"]) is not None


class CutReplies:
    """The reply the window cut in a tool loop, as far as it is written."""

    def __init__(
        self,
        window: Optional[int],
        *,
        max_tokens: Optional[int] = None,
    ):
        self.room = ReplyRoom(window or 0)
        self.text = ""
        # The part of a call or an answer that the next prompt ends in.
        self.message: Optional[dict] = None
        # The thought that was cut last, until its notes are written.
        self.thought: Optional[CutThought] = None
        # Whether the reply that has just stopped came in several parts.
        self.was_cut = False
        # How many replies in a row were cut inside a call that does not go on.
        self.stopped = 0
        self._window = window or 0
        # As much as the window is the UI's "no cap".
        self._max_tokens = None if max_tokens == window else max_tokens
        self._prefilled = False
        self._notes: list[dict] = []
        # How much of the text the newest notes stand for, and that text once the reply has ended.
        self._noted = 0
        self._told = ""
        self._shown = self._cuts = self._tokens = self._taken = 0
        self._per_token = 0.0
        # Whether the window had no room for the rest of the reply.
        self._refused = False
        # The reply that does not go on, with a call the window cut ended as the parser reads it.
        self.closed: Optional[str] = None
        # Not where the model has just copied the outline it saw.
        self._outlined = True
        self._schemas: dict = {}

    @property
    def takes_up_thoughts(self) -> bool:
        """Whether a thought the window cuts now goes on, so that nothing has to close it before."""
        return bool(self._window) and self._more(self._cuts + 1)

    @property
    def left(self) -> Optional[int]:
        """What is left of the caller's output cap, which the parts of a reply share."""
        return None if self._max_tokens is None else self._max_tokens - self._tokens

    def _more(self, cuts: int) -> bool:
        return cuts <= _CUTS or self._taken < _TOKENS

    def _spend(self, tokens: int) -> None:
        self._tokens += tokens
        # A few words each time end the run too.
        self._taken += max(tokens, _reply_floor(self._window))

    def steps(self, count: int) -> Iterator[None]:
        """``count`` steps of the loop. The rest of a cut reply is no step of its own."""
        while count > 0:
            count -= not (self.text or self.stopped)
            yield

    def joined(self, stream: Iterable) -> Iterator:
        """The stream of the next part, as that of the whole reply."""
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
        # A new reply that goes on with the thought. The reader sees one thought.
        part = part.lstrip()
        if _OPEN.startswith(part[: len(_OPEN)]) and len(part) < len(_OPEN):
            return self.text
        if part.startswith(_OPEN):
            part = part[len(_OPEN) :].lstrip()
        elif not self._prefilled:
            return f"{self.text}\n{_CLOSE}\n\n{part}"
        return f"{self.text}\n\n{part}"

    def ended(
        self,
        tokens: int,
        cut: bool = False,
    ) -> None:
        self.room.replied(tokens, cut = cut)
        self._told = self.text[: self._noted].replace(_OPEN, "").strip()
        self.text, self.message, self.thought, self._notes = "", None, None, []
        self._noted = self._shown = self._cuts = self._tokens = self._taken = 0
        self._outlined = True

    def goes_on(
        self,
        text: str,
        stats: dict,
        *,
        prefilled: bool,
        calls_begin: Iterable[str],
        calls_in: Callable[[str], list[dict]] = lambda text: [],
        schemas: Optional[dict] = None,
        ends: Container[str] = (),
    ) -> bool:
        """Whether the next request takes up the reply ``text``, which has just stopped; with
        ``thought`` set, only after its notes. A tool call begins with one of ``calls_begin``, or is
        a JSON object from its first character on; ``calls_in`` reads them all, and ``schemas`` has
        what each tool takes. A call of one that ``ends`` where its text begins again may run then.
        ``stats`` say afterwards whether the reply counts as cut."""
        if self._refused:
            # Read as it was when the window cut it; the turn ends here.
            stats["finish_reason"], self._refused, self._per_token = "length", False, 0.0
            self.ended(0)
            return False
        self.was_cut, self.closed, self._schemas = bool(self.text), None, schemas or {}
        usage = stats.get("usage") or {}
        spent = int(usage.get("completion_tokens") or 0)
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        written = text[len(self.text) :]
        # transformers and MLX each have their own word for it.
        cut = stats.get("truncated") or stats.get("finish_reason") == "length"
        # The model writes the white space at the end again.
        own, copied_alone, unfinished = text.rstrip(), False, False
        if self.message and _last_call(self.message["content"], calls_begin) is not None:
            own = _own_words(own, len(self.text))
            if own != text.rstrip():
                # It goes on from before the copy, once without an outline to copy.
                cut, stats["finish_reason"], self.closed = True, "length", own
                copied_alone = not (self._outlined or own[len(self.text) :].strip())
                self._outlined = copied_alone
            else:
                self._outlined = True
                _, said = self._parts(own, prefilled)
                if not cut and _half_written(said, calls_in, calls_begin):
                    # Taken up again, and still not written to its end.
                    cut = unfinished = True
                    stats["finish_reason"] = "length"
        if not self._window or not cut or not (spent or unfinished):
            self.ended(spent)
            self.stopped = 0
            return False
        self._cuts += 1
        self._spend(spent)
        self._prefilled = prefilled
        message = None
        text = own.rstrip()
        thought, said = self._parts(text, prefilled)
        ahead = text[: len(text) - len(said)]

        def read(said: str) -> tuple[list[dict], str]:
            """The calls in what the reply says, and that as the parser reads it."""
            calls = calls_in(said) if said else []
            if said and not calls:
                closed = _closed(said, calls_begin)
                calls = calls_in(closed)
                said = closed if calls else said
            return _typed(calls, self._schemas), said

        calls, closed = read(said)
        if closed != said:
            self.closed = ahead + closed
        has_room = self.left is None or self.left > 0
        name = calls[-1]["function"]["name"] if calls else None
        once = None
        if has_room and name in ends and name in self._schemas:
            once = _written_once(said, calls[-1], self._schemas[name], calls_begin)
        if once:
            begun, arguments, whole = once
            again, closed = read(begun)
            # A format it is not spelled right for goes on as it is.
            if again and _parsed(again[-1]["function"]["arguments"]) == _parsed(arguments):
                calls, said, text, self.closed = again, begun, ahead + begun, ahead + closed
                if whole:
                    stats.update(truncated = False, finish_reason = "tool_calls")
                    self.ended(spent)
                    self.was_cut, self.stopped = True, 0
                    return False
        if not has_room:
            self._per_token = 0.0
        elif written.strip() or not unfinished:
            self._per_token = len(written) / max(1, spent)
        if (
            has_room
            and not copied_alone
            and not unfinished
            and self._more(self._cuts)
            and written.strip()
            and not is_repetition_dominated(text[-len(written) :])
            and not _begins_again(calls)
        ):
            if said:
                limit = half_the_room(
                    self._shown,
                    written = len(written),
                    spent = spent,
                    prompt_tokens = prompt_tokens,
                    window = self._window,
                )
                message = self._ending(said, limit, calls_begin)
        else:
            thought = ""
        if message is None and not thought:
            self.ended(spent, cut = True)
            return False
        self.room.replied(spent, cut = True)
        self.text, self.message = text, message
        self._shown = len(message["content"]) if message else 0
        if message is None:
            self.thought = CutThought(
                thought, min(len(written), len(thought)), spent, prompt_tokens, self._window
            )
        return True

    def _parts(self, text: str, prefilled: bool) -> tuple[str, str]:
        """The open thought and the words of a reply, after what the notes stand for."""
        own = text[self._noted :]
        if self._noted or prefilled and not own.lstrip().startswith(_OPEN):
            own = _OPEN + own
        thought, said = _in_parts(own)
        return thought.strip(), said.strip()

    def stands_for(self, calls: list[dict], *, save: Callable) -> Optional[CutTurn]:
        """What later prompts hold for the ``calls`` of a reply that was cut and does not go on, with
        their results; None where the turn ends there. ``save`` keeps what the last one wrote."""
        if not self._per_token or self.stopped >= _STOPPED:
            return None
        self.stopped += 1
        self.was_cut = True
        room = int(float(f"{self.room.tokens * self._per_token:.2g}"))
        return cut_turn(_typed(calls, self._schemas), save = save, room_chars = room)

    def noted(self, conversation: list[dict], notes: str, spent: int) -> list[dict]:
        """``conversation`` with what stands for the thought that was cut: the ``notes`` the model
        made of it in ``spent`` tokens, and its last part. They replace the notes before them, from
        which it went on."""
        if self._notes and [m.get("content") for m in conversation[-2:]] == [
            m["content"] for m in self._notes
        ]:
            conversation = conversation[:-2]
        self._notes = [
            {"role": "assistant", "content": self.thought.carried_on(notes)},
            {"role": "user", "content": continue_after_length_message()},
        ]
        self._tokens += spent
        self._taken += spent
        self._noted = len(self.text)
        self.thought = None
        return [*conversation, *self._notes]

    def shortened(self, message: dict) -> dict:
        """``message`` as later prompts hold it: a thought that was cut would fill them, so what the
        notes stand for goes, and of a long rest only the end stays."""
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

    def _ending(self, said: str, limit: int, calls_begin: Iterable[str]) -> Optional[dict]:
        """The message the next prompt ends in: the last part of what the reply says that fits
        ``limit`` characters, and of a tool call also how it begins. None where the model cannot go
        on."""
        if len(said) > limit:
            begins = _last_call(said, calls_begin)
            ahead = start = 0
            if begins is not None:
                # The call has to be whole up to a value. A later one may begin too far down.
                values = [value.end() for value in _VALUE.finditer(said, begins)]
                start = max((at for at in values if 2 * (at - begins) <= limit), default = None)
                if start is None:
                    return None
                # What is ahead of the call can be long.
                ahead = 0 if 2 * start <= limit else begins
            said = said[ahead:start] + _in_short(
                said[start:], limit - (start - ahead), self._outlined
            )
        return {"role": "assistant", "content": said}
